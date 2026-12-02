#include "atanh_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 双缓冲，搬运与计算并行

/**
 * atanh Kernel：y = atanh(x)
 * 计算公式：atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 * 输入输出均为 float16、ND 格式；为提升精度，计算时先转换为 float32。
 * 要求输入 x 的每个元素位于 (-1, 1)。
 */
class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
    {
        GET_TILING_DATA(tilingData, tiling);
        totalLen = tilingData.totalLen;
        tileDataNum = tilingData.tileDataNum;

        uint32_t blockIdx = GetBlockIdx();
        uint32_t start = blockIdx * tilingData.perCoreDataLen;
        uint32_t remain = 0;
        if (start < totalLen) {
            remain = totalLen - start;
        }
        coreLen = (tilingData.perCoreDataLen < remain) ? tilingData.perCoreDataLen : remain;

        xGm.SetGlobalBuffer((__gm__ half *)x + start, coreLen);
        yGm.SetGlobalBuffer((__gm__ half *)y + start, coreLen);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileDataNum * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileDataNum * sizeof(half));
        pipe.InitBuffer(xFp32Buf, tileDataNum * sizeof(float));
        pipe.InitBuffer(onesBuf, tileDataNum * sizeof(float));
        pipe.InitBuffer(numBuf, tileDataNum * sizeof(float));
        pipe.InitBuffer(denBuf, tileDataNum * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (coreLen == 0) {
            return;
        }
        uint32_t loopCount = coreLen / tileDataNum;
        uint32_t tailNum = coreLen % tileDataNum;

        for (uint32_t i = 0; i < loopCount; i++) {
            CopyIn(i, tileDataNum);
            Compute(tileDataNum);
            CopyOut(i, tileDataNum);
        }
        if (tailNum > 0) {
            CopyIn(loopCount, tailNum);
            Compute(tailNum);
            CopyOut(loopCount, tailNum);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t progress, uint32_t dataLen)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileDataNum], dataLen * sizeof(half));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t dataLen)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<float> ones = onesBuf.Get<float>();
        LocalTensor<float> numerator = numBuf.Get<float>();
        LocalTensor<float> denominator = denBuf.Get<float>();

        // half -> float 提升精度
        Cast(xFp32, xLocal, RoundMode::CAST_NONE, dataLen);

        // (1 + x) / (1 - x)
        Duplicate(ones, 1.0f, dataLen);
        Add(numerator, xFp32, ones, dataLen);
        Sub(denominator, ones, xFp32, dataLen);
        Div(numerator, numerator, denominator, dataLen);

        // 0.5 * ln((1 + x) / (1 - x))
        Ln(numerator, numerator, dataLen);
        Muls(numerator, numerator, 0.5f, dataLen);

        // float -> half 写回
        Cast(yLocal, numerator, RoundMode::CAST_RINT, dataLen);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t progress, uint32_t dataLen)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[progress * tileDataNum], yLocal, dataLen * sizeof(half));
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> xFp32Buf;
    TBuf<QuePosition::VECCALC> onesBuf;
    TBuf<QuePosition::VECCALC> numBuf;
    TBuf<QuePosition::VECCALC> denBuf;

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalLen = 0;
    uint32_t tileDataNum = 0;
    uint32_t coreLen = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KernelAtanh op;
    op.Init(x, y, workspace, tiling);
    op.Process();
}
