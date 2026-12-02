// AddCustom Tiling 数据结构定义（Host 侧与 Kernel 侧共同引用）
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// AddCustom 算子 Tiling 数据：
// 将一维展平后的 totalLength 个元素按核切分为若干连续块，
// 每核内部再按 tileLength 个元素一个 tile 做"搬入-计算-搬出"流水。
struct AddCustomTilingData {
    uint32_t totalLength;    // 输入张量总元素个数（N2 * N1）
    uint32_t lengthPerCore;  // 每核分配的数据量（向上取整到 16 的倍数，保证 32B 搬运对齐）
    uint32_t tileLength;     // 每个 tile 的元素个数（16 的倍数，且 <= TILE_LENGTH_MAX）
    uint32_t tileNum;        // 每核的 tile 个数
};

#endif  // ADD_CUSTOM_TILING_H
