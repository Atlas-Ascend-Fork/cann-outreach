/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 实现（Ascend C）
 *
 * 逐元素加法：z = x + y
 * x、y、z 均为 2 维（如 [N2, N1]）float16 张量，ND 格式。
 *
 * 实现思路：
 *   1. 各 AI Core 依据自身编号与核数领取对应的 tile 区间；
 *   2. 将 GM 数据搬运到 UB，执行 Add 逐元素加法；
 *   3. 将结果写回 GM，最后一块自动处理尾部不足一个 tile 的元素。
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

/**
 * @brief 单 tile 逐元素加法：zBlock = xBlock + yBlock
 * @param xBlock 输入 tile
 * @param yBlock 输入 tile
 * @param zBlock 输出 tile
 * @param count tile 内的元素个数
 */
__aicore__ inline void AddBlock(const LocalTensor<__fp16> &xBlock,
                                const LocalTensor<__fp16> &yBlock,
                                LocalTensor<__fp16> &zBlock,
                                const int32_t count)
{
    Add(zBlock, xBlock, yBlock, count);
}

/**
 * @brief add_custom Kernel 入口函数
 * @param x 输入 x 全局内存地址
 * @param y 输入 y 全局内存地址
 * @param z 输出 z 全局内存地址
 * @param tiling tiling 数据
 */
extern "C" __global__ __aicore__ void add_custom(const GM_ADDR x, const GM_ADDR y, GM_ADDR z,
                                                 const AddCustomTiling &tiling)
{
    const uint32_t coreId = GetBlockID();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t totalBlockNum = tiling.totalBlockNum;
    const uint32_t tileLen = tiling.tileLen;
    const uint32_t totalElements = tiling.totalElements;

    // 计算本核负责的 tile 区间 [startBlock, endBlock)
    uint32_t base = totalBlockNum / coreNum;
    uint32_t rem = totalBlockNum % coreNum;
    uint32_t startBlock;
    uint32_t myBlocks;
    if (coreId < rem) {
        myBlocks = base + 1;
        startBlock = coreId * (base + 1);
    } else {
        myBlocks = base;
        startBlock = rem * (base + 1) + (coreId - rem) * base;
    }
    uint32_t endBlock = startBlock + myBlocks;

    // 申请 UB 缓冲（每个输入/输出各占一个 tile）
    TPipe pipe;
    LocalTensor<__fp16> xLocal = pipe.GetBuffer<__fp16>(tileLen);
    LocalTensor<__fp16> yLocal = pipe.GetBuffer<__fp16>(tileLen);
    LocalTensor<__fp16> zLocal = pipe.GetBuffer<__fp16>(tileLen);

    // 遍历本核负责的 tile
    for (uint32_t block = startBlock; block < endBlock; ++block) {
        uint32_t offset = block * tileLen;
        uint32_t count = tileLen;
        if (offset + count > totalElements) {
            count = totalElements - offset; // 处理尾部
        }

        // GM -> UB
        CopyIn(xLocal, x + static_cast<uint64_t>(offset) * sizeof(__fp16), count);
        CopyIn(yLocal, y + static_cast<uint64_t>(offset) * sizeof(__fp16), count);

        // 逐元素加法
        AddBlock(xLocal, yLocal, zLocal, static_cast<int32_t>(count));

        // UB -> GM
        CopyOut(z + static_cast<uint64_t>(offset) * sizeof(__fp16), zLocal, count);
    }
}
