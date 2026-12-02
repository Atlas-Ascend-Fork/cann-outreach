#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t ALIGN_NUM = 16;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t coreDataNum,
                                uint32_t lastCoreNum, uint32_t tileLength)
    {
        this->tileLength = tileLength;
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();

        this->coreOffset = blockIdx * coreDataNum;
        this->coreActualNum = (blockIdx == blockNum - 1) ? lastCoreNum : coreDataNum;
        if (this->coreOffset >= totalLength) {
            this->coreActualNum = 0;
        }

        xGm.SetGlobalBuffer((__gm__ half *)x + this->coreOffset, this->coreActualNum);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->coreOffset, this->coreActualNum);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->coreOffset, this->coreActualNum);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        uint32_t processed = 0;
        while (processed < coreActualNum) {
            uint32_t curLen = coreActualNum - processed;
            if (curLen > tileLength) {
                curLen = tileLength;
            }
            CopyIn(processed, curLen);
            Compute(curLen);
            CopyOut(processed, curLen);
            processed += curLen;
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> padParams{true, 0, 0, (half)0};

        DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
        DataCopyPad(yLocal, yGm[offset], copyParams, padParams);

        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        uint32_t computeCount = (count + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
        Add(zLocal, xLocal, yLocal, static_cast<int32_t>(computeCount));

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0, 0};
        DataCopyPad(zGm[offset], zLocal, copyParams);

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
    uint32_t coreOffset;
    uint32_t coreActualNum;
    uint32_t tileLength;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z,
            tilingData.totalLength,
            tilingData.coreDataNum,
            tilingData.lastCoreNum,
            tilingData.tileLength);
    op.Process();
}