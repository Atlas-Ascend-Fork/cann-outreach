#include "kernel_operator.h"

using namespace AscendC;

constexpr int BUFFER_NUM = 2;  // double buffer

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileLength)
    {
        this->blockLength = tileLength;
        this->tileNum = 1;
        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * tileLength, blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * tileLength, blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * tileLength, blockLength);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, blockLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, blockLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, blockLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        CopyIn();
        Compute();
        CopyOut();
    }

private:
    __aicore__ inline void CopyIn()
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm, blockLength);
        DataCopy(yLocal, yGm, blockLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, blockLength);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut()
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm, zLocal, blockLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
};

extern "C" __global__ __aicore__ void add_custom_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    AddCustomTilingData t;
    t.LoadFromBuffer(tiling);
    KernelAdd op;
    op.Init(x, y, z, t.totalLength, t.tileLength);
    op.Process();
}
