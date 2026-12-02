/*!
 * \file relu_custom.cpp
 * \brief ReluCustom 算子 Kernel 侧：Ascend C 核函数实现
 *
 * 编程范式：TPipe-TQue 的 CopyIn / Compute / CopyOut 三段式流水线，
 * BUFFER_NUM = 2 实现双缓冲，提升 Copy 与 Compute 的并行度。
 *
 * 多核切分策略：
 *   - 输入按元素展平后均分为 BLOCK_DIM 段，每核处理一段；
 *   - 段内再按 tileLength 切分为多个 tile，逐个 tile 流水处理；
 *   - 最后一核处理 totalLength 不能被整除产生的尾数。
 */
#include "kernel_operator.h"
#include "relu_custom_tiling.h"

typedef __half half;

namespace {
constexpr uint32_t BUFFER_NUM = 2; // 双缓冲
} // namespace

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TilingData &tilingData)
    {
        this->tilingData = tilingData;

        // 当前核的数据起始位置与本核实际数据长度（末核处理尾数）
        this->startPos = this->tilingData.blockLength * GetBlockIdx();
        uint32_t remain = (this->tilingData.totalLength > this->startPos)
                              ? (this->tilingData.totalLength - this->startPos)
                              : 0;
        this->coreLen = (remain < this->tilingData.blockLength) ? remain : this->tilingData.blockLength;

        // 本核需要处理的 tile 数（向上取整）
        this->tileNum = (this->coreLen + this->tilingData.tileLength - 1) / this->tilingData.tileLength;

        // 设置每个核的 Global Memory 起始地址（多核切分的关键）
        xGlobal.SetGlobalBuffer((__gm__ half *)x + this->startPos, this->coreLen);
        yGlobal.SetGlobalBuffer((__gm__ half *)y + this->startPos, this->coreLen);

        // 为队列分配 UB 内存（单位：字节），深度 BUFFER_NUM，单块 tileLength 个元素
        pipe.InitBuffer(inQueue, BUFFER_NUM, this->tilingData.tileLength * sizeof(half));
        pipe.InitBuffer(outQueue, BUFFER_NUM, this->tilingData.tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->tileNum; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 第 tileIdx 个 tile 实际处理的元素数（最后一个 tile 可能小于 tileLength）
    __aicore__ inline uint32_t GetTileLen(uint32_t tileIdx) const
    {
        uint32_t remain = this->coreLen - tileIdx * this->tilingData.tileLength;
        return (remain < this->tilingData.tileLength) ? remain : this->tilingData.tileLength;
    }

    // CopyIn：将第 tileIdx 个 tile 从 GM 搬入 VECIN 队列
    __aicore__ inline void CopyIn(uint32_t tileIdx)
    {
        LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        DataCopy(xLocal, xGlobal[tileIdx * this->tilingData.tileLength], GetTileLen(tileIdx));
        inQueue.EnQue(xLocal);
    }

    // Compute：从队列取出数据，执行 Relu（y = max(0, x)），结果入 VECOUT 队列
    __aicore__ inline void Compute(uint32_t tileIdx)
    {
        LocalTensor<half> xLocal = inQueue.DeQue<half>();
        LocalTensor<half> yLocal = outQueue.AllocTensor<half>();
        Relu(yLocal, xLocal, GetTileLen(tileIdx));
        outQueue.EnQue(yLocal);
        inQueue.FreeTensor(xLocal);
    }

    // CopyOut：将第 tileIdx 个 tile 的计算结果从 VECOUT 队列搬回 GM
    __aicore__ inline void CopyOut(uint32_t tileIdx)
    {
        LocalTensor<half> yLocal = outQueue.DeQue<half>();
        DataCopy(yGlobal[tileIdx * this->tilingData.tileLength], yLocal, GetTileLen(tileIdx));
        outQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<half> xGlobal;
    GlobalTensor<half> yGlobal;
    TilingData tilingData;
    uint32_t startPos;
    uint32_t coreLen;
    uint32_t tileNum;
};

extern "C" __global__ __aicore__ void relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(TilingData);
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, tilingData);
    op.Process();
}
