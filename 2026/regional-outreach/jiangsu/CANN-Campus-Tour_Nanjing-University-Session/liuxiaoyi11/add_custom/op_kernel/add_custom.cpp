#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int BUFFER_NUM = 2; // double buffer

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum, uint32_t alignedLength)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        this->alignedLength = alignedLength;
        // 根据是否为最后一个核，计算本核实际处理的元素数
        if (GetBlockNum() > 1 && GetBlockIdx() == GetBlockNum() - 1) {
            this->blockLength = totalLength - this->blockLength * (GetBlockNum() - 1);
        }

        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * this->alignedLength * (GetBlockNum() - 1), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * this->alignedLength * (GetBlockNum() - 1), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * this->alignedLength * (GetBlockNum() - 1), this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, alignedLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, alignedLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, alignedLength * sizeof(half));
    }
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum;
        for (int32_t i = 0; i < loopCount; i++) {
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
        DataCopy(xLocal, xGm[progress * this->alignedLength], this->alignedLength);
        DataCopy(yLocal, yGm[progress * this->alignedLength], this->alignedLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, this->alignedLength);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }
    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->alignedLength], zLocal, this->alignedLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t alignedLength;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    // 从 tiling data 中读取参数
    GET_TILING_DATA(tilingData, AscendC::AddCustomTilingData);
    KernelAdd op;
    op.Init(x, y, z,
            tilingData.totalLength,
            tilingData.tileNum,
            tilingData.alignedLength);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
#include "kernel_symbols.h"
#endif
