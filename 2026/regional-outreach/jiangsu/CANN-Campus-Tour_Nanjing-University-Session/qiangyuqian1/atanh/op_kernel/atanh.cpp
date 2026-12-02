/*
 * atanh 算子 Kernel 侧实现（AscendC）
 * 输入：x —— float16，ND 格式，4 维形状 [N4, N3, N2, N1] 拉平后处理
 * 输出：y —— float16，与 x 同形状
 * 功能：y = atanh(x)，即反双曲正切 y = 0.5 * ln((1 + x) / (1 - x))
 * 实现说明：float16 无原生 atanh 指令，先转 float32 计算，再转回 float16。
 *   计算分解：
 *     y = 0.5 * (ln(1 + x) - ln(1 - x))
 *       = 0.5 * (Ln(Add(1, x)) - Ln(Sub(1, x)))   （利用 Div 上 Ln 实现）
 */
#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2; // 双缓冲

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength,
                                uint32_t tileLength)
    {
        this->totalLength_ = totalLength;
        this->tileLength_ = tileLength;
        // tileLength 向上按元素分组（保证为单条指令可处理的数量）
        this->tileNum_ = (totalLength + tileLength - 1) / tileLength;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalLength);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalLength);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength * sizeof(half));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength * sizeof(half));
        // float32 中间缓存
        pipe_.InitBuffer(tmpBufX_, tileLength * sizeof(float));
        pipe_.InitBuffer(tmpBufY_, tileLength * sizeof(float));
        pipe_.InitBuffer(tmpBufNum_, tileLength * sizeof(float));
        pipe_.InitBuffer(tmpBufDen_, tileLength * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t loopCount = tileNum_;
        for (uint32_t i = 0; i < loopCount; i++) {
            uint32_t offset = i * tileLength_;
            uint32_t calcLen = (i == loopCount - 1)
                                   ? (totalLength_ - offset)
                                   : tileLength_;
            CopyIn(offset, calcLen);
            Compute(calcLen);
            CopyOut(offset, calcLen);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t calcLength)
    {
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        DataCopy(xLocal, xGm_[offset], calcLength);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t calcLength)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY_.AllocTensor<half>();
        LocalTensor<float> fx = tmpBufX_.Get<float>();
        LocalTensor<float> fy = tmpBufY_.Get<float>();
        LocalTensor<float> fnum = tmpBufNum_.Get<float>(); // 1 + x
        LocalTensor<float> fden = tmpBufDen_.Get<float>(); // 1 - x

        // half -> float
        Cast(fx, xLocal, RoundMode::CAST_NONE, calcLength);
        PipeBarrier<PIPE_V>();

        // 分子 1 + x，分母 1 - x
        Duplicate<float>(fnum, 1.0f, calcLength);
        PipeBarrier<PIPE_V>();
        Add(fnum, fnum, fx, calcLength);
        PipeBarrier<PIPE_V>();

        Duplicate<float>(fden, 1.0f, calcLength);
        PipeBarrier<PIPE_V>();
        Sub(fden, fden, fx, calcLength);
        PipeBarrier<PIPE_V>();

        // y = 0.5 * Ln((1 + x) / (1 - x)) = 0.5 * (Ln(1+x) - Ln(1-x))
        Ln(fnum, fnum, calcLength); // Ln(1 + x)
        PipeBarrier<PIPE_V>();
        Ln(fden, fden, calcLength); // Ln(1 - x)
        PipeBarrier<PIPE_V>();
        Sub(fy, fnum, fden, calcLength);
        PipeBarrier<PIPE_V>();
        Duplicate<float>(fnum, 0.5f, calcLength);
        PipeBarrier<PIPE_V>();
        Mul(fy, fy, fnum, calcLength);
        PipeBarrier<PIPE_V>();

        // float -> half
        Cast(yLocal, fy, RoundMode::CAST_NONE, calcLength);
        PipeBarrier<PIPE_V>();

        outQueueY_.EnQue<half>(yLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t calcLength)
    {
        LocalTensor<half> yLocal = outQueueY_.DeQue<half>();
        DataCopy(yGm_[offset], yLocal, calcLength);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<QuePosition::VECCALC> tmpBufX_;
    TBuf<QuePosition::VECCALC> tmpBufY_;
    TBuf<QuePosition::VECCALC> tmpBufNum_;
    TBuf<QuePosition::VECCALC> tmpBufDen_;

    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;

    uint32_t totalLength_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t tileNum_ = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}
