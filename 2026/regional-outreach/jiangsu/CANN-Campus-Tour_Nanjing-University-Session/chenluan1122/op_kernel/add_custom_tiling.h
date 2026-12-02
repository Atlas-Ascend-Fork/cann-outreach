/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 TilingData 结构定义，Host 侧与 Kernel 侧共同引用。
 *
 * 算子功能: z = x + y（逐元素加法）
 * 数据类型: float16 (half)    数据格式: ND    Shape: 2D [N2, N1]
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总元素个数（x 的 N2 * N1）
    uint32_t coreCount;    // 每个非尾部核的基础数据长度（16 元素对齐，保证 GM 地址按 half 向量单元对齐）
    uint32_t tileLength;   // 流水线每次搬运/计算的分块元素数（16 的倍数，且 >= 16）
};

#endif  // ADD_CUSTOM_TILING_H
