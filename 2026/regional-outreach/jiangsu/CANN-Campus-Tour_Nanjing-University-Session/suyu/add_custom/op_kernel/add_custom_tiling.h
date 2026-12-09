/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 Tiling 数据结构（Host 侧与 Kernel 侧共用）
 *
 * add_custom: z = x + y，逐元素加法
 *   x, y: 输入，2 维 ND 张量 [N2, N1]，float16
 *   z:    输出，2 维 ND 张量 [N2, N1]，float16
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数，= N2 * N1）
    uint32_t tileNum;      // 每个核上总计算数据分块个数
};

#endif  // ADD_CUSTOM_TILING_H
