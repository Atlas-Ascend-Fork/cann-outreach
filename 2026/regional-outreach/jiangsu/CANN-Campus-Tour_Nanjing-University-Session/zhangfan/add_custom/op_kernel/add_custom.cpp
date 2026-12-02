#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2; // 双缓冲，提升搬运与计算的流水并行度

using namespace AscendC;

// 与 op_host/add_custom_tiling.h 中的 AddCustomTilingData 保持一致
struct AddCustomTilingData {
    uint32_t totalLength; // 单核处理的数据长度（元素个数）
    uint32_t tileNum;     // 单核内分片数
    uint32_t blockDim;    // AI Core 数
};

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                AddCustomTilingData *tiling)
    {
        this->blockLength = tiling->totalLength;
        this->tileNum = tiling->tileNum;
        ASSERT((blockLength % tileNum) == 0);
        this->tileLength = blockLength / tileNum;

        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * GetBlockIdx(),
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * GetBlockIdx(),
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * GetBlockIdx(),
                            this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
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
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, this->tileLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t blockLength; // 单核处理的数据长度
    uint32_t tileNum;     // 单核内分片数
    uint32_t tileLength;  // 单个分片的数据长度
};

// 核函数入口：z = x + y（float16，ND 格式，2 维 shape 按一维数据流处理）
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR tiling)
{
    KernelAdd op;
    op.Init(x, y, z, reinterpret_cast<AddCustomTilingData *>(tiling));
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// host 侧直调入口（NPU 模式）
extern "C" void add_custom_do(uint32_t blockDim, void *l2ctrl, void *stream,
                              uint8_t *x, uint8_t *y, uint8_t *z, uint8_t *tiling)
{
    add_custom<<<blockDim, l2ctrl, stream>>>(x, y, z, tiling);
}
#endif
