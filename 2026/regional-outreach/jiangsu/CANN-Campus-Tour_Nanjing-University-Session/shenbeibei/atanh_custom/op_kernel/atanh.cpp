#include "kernel_operator.h"
#include "atanh_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2; // 双缓冲队列深度

/**
 * atanh 算子 Kernel 侧实现
 *
 * 计算公式：atanh(x) = 0.5 * (ln(1 + x) - ln(1 - x))
 * 为保证数值精度，先 Cast 为 float32 计算，再 Cast 回 float16。
 * 输入输出均为 float16，ND 格式，按 tileLength 分片循环处理。
 */
class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength)
    {
        this->totalLength = totalLength;
        this->tileLength = tileLength;
        this->tileNum = (totalLength + tileLength - 1) / tileLength;

        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
        // float32 计算缓冲：x、1、1+x（ln 后复用）、1-x（ln 后复用）
        pipe.InitBuffer(bufXFp32, 1, tileLength * sizeof(float));
        pipe.InitBuffer(bufOneFp32, 1, tileLength * sizeof(float));
        pipe.InitBuffer(bufNumFp32, 1, tileLength * sizeof(float));
        pipe.InitBuffer(bufDenFp32, 1, tileLength * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], tileLength);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<float> xFp32 = bufXFp32.Get<float>();
        LocalTensor<float> oneFp32 = bufOneFp32.Get<float>();
        LocalTensor<float> numFp32 = bufNumFp32.Get<float>();
        LocalTensor<float> denFp32 = bufDenFp32.Get<float>();

        // float16 -> float32，提高计算精度
        Cast(xFp32, xLocal, RoundMode::CAST_NONE, tileLength);

        // num = 1 + x, den = 1 - x
        Dup(oneFp32, 1.0f, tileLength);
        Add(numFp32, xFp32, oneFp32, tileLength);
        Sub(denFp32, oneFp32, xFp32, tileLength);

        // num = ln(1 + x) - ln(1 - x)，num/den 缓冲复用存放 ln 结果
        Ln(numFp32, numFp32, tileLength);
        Ln(denFp32, denFp32, tileLength);
        Sub(numFp32, numFp32, denFp32, tileLength);

        // y = 0.5 * num，float32 -> float16
        Muls(numFp32, numFp32, 0.5f, tileLength);

        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        Cast(yLocal, numFp32, RoundMode::CAST_RINT, tileLength);
        outQueueY.EnQue<half>(yLocal);

        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[progress * tileLength], yLocal, tileLength);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> bufXFp32;
    TBuf<QuePosition::VECCALC> bufOneFp32;
    TBuf<QuePosition::VECCALC> bufNumFp32;
    TBuf<QuePosition::VECCALC> bufDenFp32;

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalLength = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}
