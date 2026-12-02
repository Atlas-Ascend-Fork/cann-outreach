/**
 * @file add_custom.cpp
 * @brief add_custom 算子 kernel 实现：z = x + y（float16，ND 格式）
 */
#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2; // 双缓冲，减少等待

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        this->totalLength = totalLength;
        // blockLength：每个核处理的数据长度；tileLength：每次循环处理的数据长度
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = blockLength >= TILE_LENGTH ? blockLength / TILE_LENGTH : 1;
        this->tileLength = blockLength / tileNum;

        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * blockLength, blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * blockLength, blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * blockLength, blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = tileNum;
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
        DataCopy(xLocal, xGm[progress * tileLength], tileLength);
        DataCopy(yLocal, yGm[progress * tileLength], tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, tileLength); // z = x + y

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * tileLength], zLocal, tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;

    uint32_t totalLength = 0;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    static constexpr uint32_t TILE_LENGTH = 4096; // 每次 Compute 处理的元素个数
};

// 核函数入口：z = x + y，形状为 2 维 [N2, N1]，按 ND 拉平成 totalLength 处理
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tilingGm)
{
    GET_TILING_DATA(tilingData, tilingGm);
    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// 在 CPU 调试模式下不生成算子描述表
#endif
