#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2; // double buffer

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength)
    {
        this->totalLength = totalLength;
        this->tileLength = tileLength;

        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(tmpBuf, tileLength * sizeof(half) * 2);
    }

    __aicore__ inline void Process()
    {
        uint32_t loopCount = (totalLength + tileLength - 1) / tileLength;
        for (uint32_t i = 0; i < loopCount; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        uint32_t offset = progress * tileLength;
        uint32_t count = (totalLength - offset < tileLength) ? (totalLength - offset) : tileLength;
        DataCopy(xLocal, xGm[offset], count * sizeof(half));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t progress)
    {
        // atanh(x) = 0.5 * ln((1 + x) / (1 - x))
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        LocalTensor<half> t = tmpBuf.Get<half>();
        LocalTensor<half> s = t[tileLength];

        uint32_t offset = progress * tileLength;
        uint32_t count = (totalLength - offset < tileLength) ? (totalLength - offset) : tileLength;

        Adds(t, xLocal, (half)1.0f, count);      // t = 1 + x
        Muls(s, xLocal, (half)-1.0f, count);     // s = -x
        Adds(s, s, (half)1.0f, count);           // s = 1 - x
        Div(yLocal, t, s, count);                // y = (1 + x) / (1 - x)
        Ln(yLocal, yLocal, count);               // y = ln(...)
        Muls(yLocal, yLocal, (half)0.5f, count); // y = 0.5 * ln(...)

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        uint32_t offset = progress * tileLength;
        uint32_t count = (totalLength - offset < tileLength) ? (totalLength - offset) : tileLength;
        DataCopy(yGm[offset], yLocal, count * sizeof(half));
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    GlobalTensor<half> xGm, yGm;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<TPosition::VECCALC> tmpBuf;
    uint32_t totalLength = 0;
    uint32_t tileLength = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling, AtanhTilingData);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}
