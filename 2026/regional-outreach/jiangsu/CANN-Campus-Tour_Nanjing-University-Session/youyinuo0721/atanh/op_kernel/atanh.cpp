#include "kernel_operator.h"

#include "atanh_tiling.h"

using namespace AscendC;

constexpr int32_t kBufferNum = 2; // double buffering

/**
 * atanh 算子 Kernel 侧实现
 * 输入 x: float16, ND, 4 维 [N4, N3, N2, N1]（按一维数据流处理）
 * 输出 y: float16, ND, 与输入同形
 * 计算公式: y = 0.5 * ln((1 + x) / (1 - x))，定义域 |x| < 1
 */
class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                uint32_t perCoreNum, uint32_t tileNum,
                                uint32_t tileLength, uint32_t lastTileLength)
    {
        this->tileNum = tileNum;
        this->tileLength = tileLength;
        this->lastTileLength = lastTileLength;

        // 各核处理自己负责的数据分片
        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * perCoreNum, perCoreNum);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * perCoreNum, perCoreNum);

        pipe.InitBuffer(inQueue, kBufferNum, tileLength * sizeof(half));
        pipe.InitBuffer(outQueue, kBufferNum, tileLength * sizeof(half));
        // 中间变量区：t1、t2、t3 三块与 tile 等长的临时空间
        pipe.InitBuffer(calcBuf, 3 * tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < static_cast<int32_t>(this->tileNum); i++) {
            uint32_t length = (i == static_cast<int32_t>(this->tileNum) - 1)
                                  ? this->lastTileLength
                                  : this->tileLength;
            CopyIn(i, length);
            Compute(i, length);
            CopyOut(i, length);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        // 使用 DataCopyPad 支持任意长度的尾块搬运
        DataCopyExtParams copyParams{1, length * sizeof(half), 0, 0, 0};
        DataCopyPadExtParams<half> padParams{true, 0, 0, 0};
        DataCopyPad(xLocal, xGm[progress * this->tileLength], copyParams, padParams);
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueue.DeQue<half>();
        LocalTensor<half> yLocal = outQueue.AllocTensor<half>();

        LocalTensor<half> t1 = calcBuf.Get<half>();
        LocalTensor<half> t2 = calcBuf.Get<half>()[this->tileLength];
        LocalTensor<half> t3 = calcBuf.Get<half>()[this->tileLength * 2];

        // t3 = 1（全 1 向量）
        Duplicate(t3, (half)1.0f, length);
        // t1 = 1 + x, t2 = 1 - x
        Add(t1, xLocal, t3, length);
        Sub(t2, t3, xLocal, length);
        // t3 = (1 + x) / (1 - x)
        Div(t3, t1, t2, length);
        // y = ln(t3) * 0.5
        Ln(yLocal, t3, length);
        Muls(yLocal, yLocal, (half)0.5f, length);

        outQueue.EnQue<half>(yLocal);
        inQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress, uint32_t length)
    {
        LocalTensor<half> yLocal = outQueue.DeQue<half>();
        DataCopyExtParams copyParams{1, length * sizeof(half), 0, 0, 0};
        DataCopyPad(yGm[progress * this->tileLength], yLocal, copyParams);
        outQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, kBufferNum> inQueue;
    TQue<QuePosition::VECOUT, kBufferNum> outQueue;
    TBuf<QuePosition::VECCALC> calcBuf;

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    uint32_t lastTileLength = 0;
};

// Kernel 入口，与算子名 atanh 保持一致
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.perCoreNum, tilingData.tileNum,
            tilingData.tileLength, tilingData.lastTileLength);
    op.Process();
}
