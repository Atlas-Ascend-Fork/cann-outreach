#include "kernel_operator.h"

constexpr uint32_t BUFFER_NUM = 2; // 双缓冲

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength,
                                uint32_t tileNum, uint32_t tileLength, uint32_t tailLength)
    {
        this->blockLength = totalLength;
        this->tileNum = tileNum;
        this->tileLength = tileLength;
        this->tailLength = tailLength;

        xGm.SetGlobalBuffer((__gm__ half*)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half*)y, totalLength);
        zGm.SetGlobalBuffer((__gm__ half*)z, totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        uint32_t copyLength = (progress == tileNum - 1) ? tailLength : tileLength;
        AscendC::DataCopy(xLocal, xGm[progress * tileLength], copyLength * sizeof(half));
        AscendC::DataCopy(yLocal, yGm[progress * tileLength], copyLength * sizeof(half));
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        uint32_t computeLength = (progress == tileNum - 1) ? tailLength : tileLength;
        // z = x + y
        AscendC::Add(zLocal, xLocal, yLocal, computeLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        uint32_t copyLength = (progress == tileNum - 1) ? tailLength : tileLength;
        AscendC::DataCopy(zGm[progress * tileLength], zLocal, copyLength * sizeof(half));
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QUEID0, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QUEID0, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::QUEID0, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    AscendC::GlobalTensor<half> zGm;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    uint32_t tailLength = 0;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    KernelAddCustom op;
    // 从 tiling 缓冲读取参数
    uint32_t* tilingPtr = reinterpret_cast<uint32_t*>(tiling);
    uint32_t totalLength = tilingPtr[0];
    uint32_t tileNum = tilingPtr[1];
    uint32_t tileLength = tilingPtr[2];
    uint32_t tailLength = tilingPtr[3];
    op.Init(x, y, z, totalLength, tileNum, tileLength, tailLength);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
#include "acl/acl.h"
#endif
