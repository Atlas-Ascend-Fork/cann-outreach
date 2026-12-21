#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom()
    {
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                               uint32_t totalRepeatTime, uint32_t realInputSize,
                               uint32_t tileSize)
    {
        this->totalRepeatTime = totalRepeatTime;
        this->realInputSize = realInputSize;
        this->tileSize = tileSize;

        xGm.SetGlobalBuffer((__half *)x, totalRepeatTime * realInputSize);
        yGm.SetGlobalBuffer((__half *)y, totalRepeatTime * realInputSize);
        zGm.SetGlobalBuffer((__half *)z, totalRepeatTime * realInputSize);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileSize * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileSize * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileSize * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = totalRepeatTime;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn();
            Compute();
            CopyOut();
        }
    }

private:
    __aicore__ inline void CopyIn()
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();

        DataCopy(xLocal, xGm, realInputSize);
        DataCopy(yLocal, yGm, realInputSize);

        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(half, zLocal, xLocal, yLocal, realInputSize);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut()
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm, zLocal, realInputSize);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    uint32_t totalRepeatTime;
    uint32_t realInputSize;
    uint32_t tileSize;
};

extern "C" __global__ __aicore__ void add_custom_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    KernelAddCustom op;
    op.Init(x, y, z, 1, 1, 1);
    op.Process();
}