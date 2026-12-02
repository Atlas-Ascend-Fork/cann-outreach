/**
 * @file add_custom.cpp
 * @brief add_custom 算子的 AI Core kernel 实现
 *
 * 功能：对两个输入张量 x、y 执行逐元素加法，输出 z = x + y
 * Shape：2 维 [N2, N1]（按一维连续数据处理）
 * 数据类型：float16
 * 数据格式：ND
 */
#include "kernel_operator.h"

#if !defined(__CCE_KT_TEST__)
// 每个核同时使用双缓冲时需要的 buffer 数量
constexpr int32_t BUFFER_NUM = 2;
#else
#include "kernel_operator_list_taskfusion.h"
#endif

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = blockLength / TILE_LENGTH + (blockLength % TILE_LENGTH != 0);

        // 设置全局内存地址
        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockNum() * GetBlockIdx() * blockLength, blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockNum() * GetBlockIdx() * blockLength, blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockNum() * GetBlockIdx() * blockLength, blockLength);

        // 双缓冲：分配双倍的 pipe buffer
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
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
        DataCopy(xLocal, xGm[progress * TILE_LENGTH], TILE_LENGTH * sizeof(half));
        DataCopy(yLocal, yGm[progress * TILE_LENGTH], TILE_LENGTH * sizeof(half));
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // z = x + y
        Add(zLocal, xLocal, yLocal, TILE_LENGTH);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * TILE_LENGTH], zLocal, TILE_LENGTH * sizeof(half));
        outQueueZ.FreeTensor(zLocal);
    }

private:
    static constexpr uint32_t TILE_LENGTH = 2048;  // 每次搬运/计算的元素个数

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;

    uint32_t blockLength = 0;  // 每个 core 处理的元素个数
    uint32_t tileNum = 0;      // 每个 core 分片循环的次数
};

/**
 * @brief add_custom 算子核函数入口
 * @param x 输入张量 x（fp16, ND）
 * @param y 输入张量 y（fp16, ND）
 * @param z 输出张量 z = x + y（fp16, ND）
 * @param totalLength 张量元素总数（N2 * N1）
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
{
    KernelAdd op;
    op.Init(x, y, z, totalLength);
    op.Process();
}

#ifndef __CCE_KT_TEST__
// Host 侧核函数调用封装
void add_custom_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *x, uint8_t *y,
                   uint8_t *z, uint32_t totalLength)
{
    add_custom<<<blockDim, l2ctrl, stream>>>(x, y, z, totalLength);
}
#endif
