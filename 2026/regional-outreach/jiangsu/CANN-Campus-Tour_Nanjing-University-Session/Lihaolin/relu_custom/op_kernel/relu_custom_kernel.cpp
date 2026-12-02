#include "kernel_operator.h"
#include "../op_host/relu_custom_tiling.h"

using namespace AscendC;

class KernelRelu {
public:
    __aicore__ KernelRelu() {}
    __aicore__ ~KernelRelu() {}

    __aicore__ void Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
    {
        GET_TILING_DATA(tData, tiling);
        this->total = tData.total;
        this->tileLength = tData.tileLength;
        this->tileNum = tData.tileNum;

        xGm.SetGlobalBuffer((__gm__ half *)x, total);
        yGm.SetGlobalBuffer((__gm__ half *)y, total);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ void Process()
    {
        for (int32_t i = 0; i < tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        uint32_t copyLen = GetTileLen(progress);
        DataCopy(xLocal, xGm[progress * tileLength], copyLen * sizeof(half));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        // y = max(x, 0)，即 Relu
        Maxs(yLocal, xLocal, (half)0.0f, GetTileLen(progress));
        outQueueY.EnQue(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        uint32_t copyLen = GetTileLen(progress);
        DataCopy(yGm[progress * tileLength], yLocal, copyLen * sizeof(half));
        outQueueY.FreeTensor(yLocal);
    }

    // 最后一个 tile 处理尾部不足 tileLength 的数据
    __aicore__ uint32_t GetTileLen(int32_t progress)
    {
        return (progress == tileNum - 1 && total % tileLength != 0) ? total % tileLength : tileLength;
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t total = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
    constexpr static int32_t BUFFER_NUM = 2;
};

extern "C" __global__ __aicore__ void relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    KernelRelu op;
    op.Init(x, y, tiling);
    op.Process();
}
