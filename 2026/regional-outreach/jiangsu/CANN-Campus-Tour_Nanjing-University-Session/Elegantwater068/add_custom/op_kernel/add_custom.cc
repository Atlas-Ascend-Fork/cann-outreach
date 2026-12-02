/**
 * @file    add_custom.cc
 * @brief   add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 功能：对两个 float16 输入张量 x、y 执行逐元素加法，输出结果张量 z。
 *       数学公式：z = x + y
 * 约束：x、y、z 均为 2 维张量 [N2, N1]，数据类型 float16，数据格式 ND。
 *
 * 实现思路：
 *   - 将整张量按 BLOCK_SIZE 个元素切分为若干“整块”，剩余不足一整块的部分为“尾部”。
 *   - 每个 AI Core 通过 MTE1（GM->UB）搬运 x、y，经 MTE2 执行 Add，再由 MTE3（UB->GM）写回 z。
 *   - 逐块串行处理，保证 GM 地址偏移正确、结果完整。
 */
#include "kernel_operator.h"
#include "tiling.h"

using namespace AscendC;

// 每个 block 处理的元素个数。
// 取 16384 个 half（共 3 个 buffer 时约 96KB），适配主流 SoC 的 Unified Buffer 容量。
constexpr uint32_t BLOCK_SIZE = 16384;

/**
 * @brief 处理单个数据块：搬运当前块的 x、y，执行加法，写回 z。
 *
 * @param[in]  xQueue   x 输入队列（AQ）
 * @param[in]  yQueue   y 输入队列（BQ）
 * @param[out] zQueue   z 输出队列（CQ）
 * @param[in]  x        x 在 GM 上的首地址
 * @param[in]  y        y 在 GM 上的首地址
 * @param[out] z        z 在 GM 上的首地址
 * @param[in]  offset   当前块在张量中的起始元素下标
 * @param[in]  count    当前块处理的元素个数
 */
__aicore__ inline void ProcessBlock(TQue<QuePos::AQ, 1> &xQueue,
                                    TQue<QuePos::BQ, 1> &yQueue,
                                    TQue<QuePos::CQ, 1> &zQueue,
                                    GM_ADDR x,
                                    GM_ADDR y,
                                    GM_ADDR z,
                                    uint32_t offset,
                                    uint32_t count) {
    // MTE1：GM -> UB，搬运当前块的 x、y
    DataCopy(xQueue.Get(), x + offset * sizeof(half), count);
    DataCopy(yQueue.Get(), y + offset * sizeof(half), count);

    // MTE2：逐元素加法 z = x + y
    Add(zQueue.Get(), xQueue.Get(), yQueue.Get(), count);

    // MTE3：UB -> GM，写回当前块结果
    DataCopy(z + offset * sizeof(half), zQueue.Get(), count);
}

/**
 * @brief add_custom 算子主计算函数
 *
 * @param[in]  x           x 在 GM 上的首地址
 * @param[in]  y           y 在 GM 上的首地址
 * @param[out] z           z 在 GM 上的首地址
 * @param[in]  tilingData  Host 侧计算得到的 Tiling 参数
 */
__aicore__ inline void AddKernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, const AddTilingData &tilingData) {
    TPipe pipe;
    TQue<QuePos::AQ, 1> xQueue;
    TQue<QuePos::BQ, 1> yQueue;
    TQue<QuePos::CQ, 1> zQueue;

    // 初始化队列，每块缓冲 BLOCK_SIZE 个 half 元素
    xQueue.InitBuffer(pipe, sizeof(half) * BLOCK_SIZE);
    yQueue.InitBuffer(pipe, sizeof(half) * BLOCK_SIZE);
    zQueue.InitBuffer(pipe, sizeof(half) * BLOCK_SIZE);

    // 处理所有整块
    for (uint32_t i = 0; i < tilingData.blockNum; ++i) {
        const uint32_t offset = i * BLOCK_SIZE;
        ProcessBlock(xQueue, yQueue, zQueue, x, y, z, offset, BLOCK_SIZE);
    }

    // 处理尾部不足一整块的数据
    if (tilingData.tailNum > 0) {
        const uint32_t offset = tilingData.blockNum * BLOCK_SIZE;
        ProcessBlock(xQueue, yQueue, zQueue, x, y, z, offset, tilingData.tailNum);
    }
}

/**
 * @brief add_custom 算子 Kernel 入口（对外导出符号）
 *
 * @param[in]  x      x 在 GM 上的首地址
 * @param[in]  y      y 在 GM 上的首地址
 * @param[out] z      z 在 GM 上的首地址
 * @param[in]  tiling Host 侧序列化的 Tiling 数据（GM 地址）
 */
extern "C" __global__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling) {
    AddTilingData *tilingData = reinterpret_cast<AddTilingData *>(tiling);
    AddKernel(x, y, z, *tilingData);
}
