#include "kernel_operator.h"

using namespace AscendC;

constexpr int BUFFER_NUM = 2; // 双缓冲

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t tileNum, uint32_t blockLength,
                                uint32_t lastBlockLength)
    {
        this->tileNum = tileNum;
        this->blockLength = blockLength;
        this->lastBlockLength = lastBlockLength;

        xGm.SetGlobalBuffer((__gm__ half *)x);
        yGm.SetGlobalBuffer((__gm__ half *)y);
        zGm.SetGlobalBuffer((__gm__ half *)z);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, blockLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, blockLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, blockLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < this->tileNum; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        uint32_t length = (progress == this->tileNum - 1) ? this->lastBlockLength : this->blockLength;
        DataCopy(xLocal, xGm[progress * this->blockLength], length * sizeof(half));
        DataCopy(yLocal, yGm[progress * this->blockLength], length * sizeof(half));
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        uint32_t length = (progress == this->tileNum - 1) ? this->lastBlockLength : this->blockLength;
        Add(zLocal, xLocal, yLocal, length);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        uint32_t length = (progress == this->tileNum - 1) ? this->lastBlockLength : this->blockLength;
        DataCopy(zGm[progress * this->blockLength], zLocal, length * sizeof(half));
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t tileNum = 0;
    uint32_t blockLength = 0;
    uint32_t lastBlockLength = 0;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.tileNum, tilingData.blockLength, tilingData.lastBlockLength);
    if (TILING_KEY_IS(0)) {
        op.Process();
    }
}

#ifndef ASCENDC_CPU_DEBUG
#include "acl/acl.h"
#endif

#ifndef __CCE_KT_TEST__
// AscendC 算子入口，由框架调用
extern "C" __global__ __aicore__ void add_custom_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    add_custom(x, y, z, workspace, tiling);
}
#endif
