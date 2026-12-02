/**
 * Relu 算子 Kernel 侧实现（Ascend C）
 *
 * 计算：y = max(0, x)，逐元素，float16
 *
 * 实现采用 Vector 编程范式 CopyIn -> Compute -> CopyOut 三段式循环，
 * 双缓冲（BUFFER_NUM = 2）实现搬运与计算流水线：
 *   - GM -> UB：DataCopy（MTE2）
 *   - UB 内计算：Relu（VEC）
 *   - UB -> GM：DataCopy（MTE3）
 *
 * 多核切分：Host 侧 SetBlockDim(BLOCK_DIM=8) 启动 8 个 AICore，
 * 每个核通过 GetBlockIdx() 计算自己在 GM 上的起始偏移；
 * 单核数据再按 TILE_NUM 切分为 tile，长度 tileLength = blockLength / TILE_NUM / BUFFER_NUM。
 */
#include "kernel_operator.h"
#include "../op_host/relu_tiling.h"  // TilingData 与 Host 侧共用同一份定义

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 每个队列的 tensor 个数（双缓冲）

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}
    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, uint32_t totalLength, uint32_t tileNum)
    {
        // 每个核处理 totalLength / 核数 个元素（GetBlockNum() 与 Host 侧 SetBlockDim 一致）
        this->blockLength = totalLength / AscendC::GetBlockNum();
        // 双缓冲：单核数据再切成 tileNum * BUFFER_NUM 个 tile
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        // 多核并行切分：按当前核编号设置本核 GM 数据起始地址
        xGm.SetGlobalBuffer((__gm__ half*)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half*)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);

        // pipe 为队列分配 UB 内存，单位为字节
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
    }
    __aicore__ inline void Process()
    {
        // 双缓冲，循环次数需翻倍
        int32_t loopCount = tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        // 从输入队列分配 local tensor
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        // 将第 progress 个 tile 从 GM 搬入 UB
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        // 入队 VECIN
        inQueueX.EnQue(xLocal);
    }
    __aicore__ inline void Compute(int32_t progress)
    {
        // 从 VECIN 队列取出输入
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        // 从输出队列分配 local tensor
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        // Relu：y = max(x, 0)
        Relu(yLocal, xLocal, this->tileLength);
        // 结果入队 VECOUT
        outQueueY.EnQue<half>(yLocal);
        // 释放输入 tensor 供复用
        inQueueX.FreeTensor(xLocal);
    }
    __aicore__ inline void CopyOut(int32_t progress)
    {
        // 从 VECOUT 队列取出结果
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        // 将第 progress 个 tile 从 UB 搬回 GM
        DataCopy(yGm[progress * this->tileLength], yLocal, this->tileLength);
        // 释放输出 tensor 供复用
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t blockLength;  // 当前核处理的数据长度（元素个数）
    uint32_t tileLength;   // 单个 tile 的长度（元素个数）
};

extern "C" __global__ __aicore__ void relu(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* workspace,
                                           __gm__ uint8_t* tiling)
{
    // 仅使用 Vector 计算
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // 解析 Host 侧写入的 TilingData
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}
