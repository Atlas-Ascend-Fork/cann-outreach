/**
 * @file relu_kernel.cpp
 * @brief Relu 算子 Kernel 实现（AscendC 框架）
 *
 * 算子说明：
 *   - 输入：  1 个，float16，ND 格式，4 维 shape [N4, N3, N2, N1]
 *   - 输出：  1 个，float16，ND 格式，shape 与输入相同
 *   - 功能：  y = max(x, 0)
 *
 * 实现说明：
 *   - ND 格式下 4 维张量按一维元素序列处理；
 *   - 数据按 core -> tile 两级切分，各核处理连续 block，
 *     block 内部按 tileLength 分片，配合双缓冲（BUFFER_NUM）流水；
 *   - ReLU 通过 Max(x, 0) 实现，尾块（不能被 REPEAT_LENGTH 整除的部分）
 *     使用掩码（mask）处理，避免越界访存。
 */
#include "kernel_operator.h"
#include "../op_host/relu_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;       // 双缓冲
constexpr uint32_t REPEAT_LENGTH = 128;  // fp16 下单个 repeat 处理的元素个数（256B / 2B）

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData *tiling, TPipe *pipe)
    {
        this->totalNum = tiling->get_totalNum();
        this->usedCoreNum = tiling->get_usedCoreNum();
        this->tileLength = tiling->get_tileLength();
        this->tileNum = tiling->get_tileNum();
        this->tailLength = tiling->get_tailLength();

        // 各核处理连续数据块，最后一个核处理剩余部分
        uint32_t blockIdx = GetBlockIdx();
        this->blockOffset = blockIdx * tiling->get_blockLength();
        this->blockLength = (blockIdx == usedCoreNum - 1)
                                ? (totalNum - this->blockOffset)
                                : tiling->get_blockLength();

        // 设置 GM 全局缓冲
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockOffset, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockOffset, this->blockLength);

        // 申请片上内存
        pipe->InitBuffer(inQueue, BUFFER_NUM, tileLength * sizeof(half));
        pipe->InitBuffer(outQueue, BUFFER_NUM, tileLength * sizeof(half));
        pipe->InitBuffer(zeroBuf, tileLength * sizeof(half));

        zLocal = zeroBuf.Get<half>();
        Duplicate(zLocal, (half)0, tileLength);
    }

    __aicore__ inline void Process()
    {
        uint32_t fullTileCount = (tailLength > 0) ? (tileNum - 1) : tileNum;

        // 满块流水处理：CopyIn -> Compute -> CopyOut
        for (uint32_t i = 0; i < fullTileCount; i++) {
            CopyIn(i, tileLength);
            Compute(i, tileLength);
            CopyOut(i, tileLength);
        }

        // 尾块处理
        if (tailLength > 0) {
            CopyIn(fullTileCount, tailLength);
            Compute(fullTileCount, tailLength);
            CopyOut(fullTileCount, tailLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], length);
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueue.DeQue<half>();
        LocalTensor<half> yLocal = outQueue.AllocTensor<half>();

        uint32_t repeatTimes = length / REPEAT_LENGTH;
        uint32_t rem = length % REPEAT_LENGTH;

        // 满 repeat 部分使用全 1 掩码
        if (repeatTimes > 0) {
            uint64_t mask[2] = {~(uint64_t)0, ~(uint64_t)0};
            Max(yLocal, xLocal, zLocal, mask, repeatTimes, {1, 1, 1, 8, 8, 8});
        }

        // 尾部不足一个 repeat 的部分使用位掩码，只计算有效元素
        if (rem > 0) {
            uint64_t mask[2] = {0, 0};
            if (rem >= 64) {
                mask[0] = ~(uint64_t)0;
                if (rem > 64) {
                    mask[1] = ((uint64_t)1 << (rem - 64)) - 1;
                }
            } else {
                mask[0] = ((uint64_t)1 << rem) - 1;
            }
            uint32_t base = repeatTimes * REPEAT_LENGTH;
            Max(yLocal[base], xLocal[base], zLocal[base], mask, 1, {1, 1, 1, 8, 8, 8});
        }

        inQueue.FreeTensor(xLocal);
        outQueue.EnQue(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t progress, uint32_t length)
    {
        LocalTensor<half> yLocal = outQueue.DeQue<half>();
        DataCopy(yGm[progress * tileLength], yLocal, length);
        outQueue.FreeTensor(yLocal);
    }

private:
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<QuePosition::VECCALC> zeroBuf;
    LocalTensor<half> zLocal;  // 全 0 张量，用于 Max(x, 0) 实现 ReLU

    uint32_t totalNum = 0;
    uint32_t usedCoreNum = 1;
    uint32_t blockOffset = 0;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    uint32_t tailLength = 0;
};

// Kernel 入口函数，Host 侧按算子名（小写）进行关联
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    TPipe pipe;
    op.Init(x, y, &tilingData, &pipe);
    op.Process();
}
