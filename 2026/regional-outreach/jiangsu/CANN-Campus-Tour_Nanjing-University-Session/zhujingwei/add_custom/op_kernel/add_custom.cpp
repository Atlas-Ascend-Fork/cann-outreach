/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Ascend C 实现（op_kernel）：逐元素加法 z = x + y
 *
 * 输入 x, y：2 维 ND 张量 [N2, N1]，float16
 * 输出 z  ：2 维 ND 张量 [N2, N1]，float16
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

/**
 * @brief add_custom 算子核函数：逐元素加法 z = x + y
 *
 * 将 2D ND 张量按行主序展平为一维，按块(round-robin)划分到各 AICore，
 * 每个块内：gmem -> ub 搬运，Vector Add 计算，ub -> gmem 写回。
 *
 * @param[in]  x      输入张量 1（2D ND, float16）
 * @param[in]  y      输入张量 2（2D ND, float16）
 * @param[out] z      输出张量（2D ND, float16）
 * @param[in]  tiling tiling 参数（由 AddCustomTilingFunc 在 host 侧计算）
 */
extern "C" __aicore__ inline void AddCustom(const __gm__ half *x, const __gm__ half *y,
                                            __gm__ half *z, const AddCustomTiling &tiling)
{
    TPipe pipe;
    TQue<QuePosition::LOCAL_IN, 1> xQue;
    TQue<QuePosition::LOCAL_IN, 1> yQue;
    TQue<QuePosition::LOCAL_OUT, 1> zQue;
    xQue.InitBuffer(pipe);
    yQue.InitBuffer(pipe);
    zQue.InitBuffer(pipe);

    // 当前 AICore 编号与 AICore 总数，块按 coreId 起点轮转领取
    const uint32_t coreId = GetAICoreNumInBlock();
    const uint32_t coreCount = static_cast<uint32_t>(tiling.coreCount);

    for (uint64_t blockId = coreId; blockId < tiling.totalBlocks; blockId += coreCount) {
        const uint64_t offset = blockId * tiling.blockSize;
        // 末块可能不满一个 block
        const uint32_t len = (tiling.blockSize < tiling.totalLen - offset)
                                 ? static_cast<uint32_t>(tiling.blockSize)
                                 : static_cast<uint32_t>(tiling.totalLen - offset);

        auto xBuf = xQue.AllocTensor<half>();
        auto yBuf = yQue.AllocTensor<half>();
        auto zBuf = zQue.AllocTensor<half>();

        // 全局内存 -> 统一缓冲
        DataCopy(xBuf, x + offset, len);
        DataCopy(yBuf, y + offset, len);

        // Vector 逐元素加法：z = x + y
        Add(zBuf, xBuf, yBuf, len);

        // 统一缓冲 -> 全局内存
        DataCopy(z + offset, zBuf, len);

        xQue.FreeTensor(xBuf);
        yQue.FreeTensor(yBuf);
        zQue.FreeTensor(zBuf);
    }
}
