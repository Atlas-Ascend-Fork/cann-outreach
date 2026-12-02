/**
 * @file    add_custom_tiling.cpp
 * @brief   add_custom 算子 Host 侧 Tiling 参数计算实现
 */
#include "add_custom_tiling.h"

namespace {
/**
 * @brief 单块元素个数
 *
 * 8192 个 float16 元素 = 16KB, 单块数据可完整放入 L1/UB 缓冲区
 * (AI Core L1 2MB, UB 192KB), 且满足 32 字节拷贝对齐要求。
 */
constexpr uint32_t BLOCK_ELEM = 8192;

/** float16 逐元素拷贝的元素对齐粒度 (32 字节 / 2 字节) */
constexpr uint32_t ALIGN_ELEM = 16;
} // namespace

bool TilingAddCustom(uint32_t totalElem, uint32_t coreNum, TilingAddCustom *tiling)
{
    if (tiling == nullptr) {
        return false;
    }
    if (totalElem == 0 || coreNum == 0) {
        return false;
    }
    // 逐元素拷贝要求 32 字节对齐, float16 下元素数须为 16 的整数倍
    if (totalElem % ALIGN_ELEM != 0) {
        return false;
    }

    tiling->coreNum = coreNum;
    tiling->totalElem = totalElem;
    tiling->blockDim = BLOCK_ELEM;
    tiling->blockNum = (totalElem + BLOCK_ELEM - 1) / BLOCK_ELEM;
    tiling->blockNumPerCore = (tiling->blockNum + coreNum - 1) / coreNum;
    return true;
}
