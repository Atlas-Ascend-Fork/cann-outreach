/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2023. All rights reserved.
 *
 * Function : z = x + y
 *
 * add_custom 算子核函数实现（Ascend C 矢量算子）
 *  - 输入 x、y：float16（half），ND 格式，2 维 [N2, N1]
 *  - 输出 z：  float16（half），ND 格式，shape 与输入一致
 *  - Tiling 策略：
 *      * BLOCK_DIM 个 AI Core 并行，每个 Core 处理 blockLength = totalLength / BLOCK_DIM 个元素
 *      * 每个 Core 内部再均分为 TILE_NUM 个 tile，tileLength = blockLength / TILE_NUM / BUFFER_NUM
 *      * 采用双缓冲（BUFFER_NUM = 2）实现 "搬入(CopyIn) - 计算(Compute) - 搬出(CopyOut)" 三级流水
 */
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲个数，实现数据搬运与计算的重叠（流水线）

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：根据 Host 侧传入的 Tiling 数据，设置本 Core 的数据范围与 UB 缓冲
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        // 每个 Core 上需要计算的数据长度
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        ASSERT(tileNum != 0 && "tile num can not be zero!");
        // 每个分块（tile）的数据长度
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        // 设置本 Core 负责的 GM 数据段起点与长度（按 Core 序号均分）
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * GetBlockIdx(), this->blockLength);

        // 通过 Pipe 内存管理对象为输入输出 Queue 分配 UB 内存，单位：字节
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    // 核心处理：循环执行 "搬入 - 计算 - 搬出" 三级流水
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 搬入：将第 progress 个 tile 从 GM 拷贝到 UB（VECIN Queue）
    __aicore__ inline void CopyIn(int32_t progress)
    {
        // 从 Queue 中分配输入 LocalTensor
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        // GM -> UB
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        // 入队
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：z = x + y，调用 Ascend C 矢量 Add 算子完成逐元素加法
    __aicore__ inline void Compute(int32_t progress)
    {
        // 从 VECIN Queue 中取出输入
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        // 分配输出 LocalTensor
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        // 调用 Add 指令进行逐元素加法：zLocal = xLocal + yLocal
        Add(zLocal, xLocal, yLocal, this->tileLength);
        // 结果入 VECOUT Queue
        outQueueZ.EnQue<half>(zLocal);
        // 释放输入 LocalTensor，供下一轮复用
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：将第 progress 个 tile 的结果从 UB 写回 GM
    __aicore__ inline void CopyOut(int32_t progress)
    {
        // 从 VECOUT Queue 中取出结果
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        // UB -> GM
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        // 释放输出 LocalTensor
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;                                          // Pipe 内存管理对象
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;  // 输入 Queue（VECIN）
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;    // 输出 Queue（VECOUT）
    GlobalTensor<half> xGm;                              // 输入 x 的 GM 管理对象
    GlobalTensor<half> yGm;                              // 输入 y 的 GM 管理对象
    GlobalTensor<half> zGm;                              // 输出 z 的 GM 管理对象
    uint32_t blockLength;                                // 每个 Core 的计算数据长度
    uint32_t tileNum;                                    // 每个 Core 的数据分块数
    uint32_t tileLength;                                 // 每个分块的数据长度
};

// 算子核函数入口（函数名需与算子名一致：add_custom）
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    (void)workspace;
    // 获取 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tiling_data, tiling);
    // 初始化算子类并完成核心计算
    KernelAdd op;
    op.Init(x, y, z, tiling_data.totalLength, tiling_data.tileNum);
    op.Process();
}

#ifndef __CCE_KT_TEST__
// 算子核函数直调入口（用于本地快速验证，无需框架拉起）
void add_custom_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *x, uint8_t *y, uint8_t *z,
                   uint8_t *workspace, uint8_t *tiling)
{
    add_custom<<<blockDim, l2ctrl, stream>>>(x, y, z, workspace, tiling);
}
#endif
