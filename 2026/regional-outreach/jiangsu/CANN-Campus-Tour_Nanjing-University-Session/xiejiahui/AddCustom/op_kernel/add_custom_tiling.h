/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子的 Tiling 数据结构定义（Host 与 Kernel 共用）
 *
 * add_custom 对两个 2 维 [N2, N1] float16 张量执行逐元素加法：z = x + y。
 * 由于数据格式为 ND（内存中连续存储），整个 2 维张量可以按
 * totalLength = N2 * N1 个元素的一维数组处理，
 * 因此 Tiling 只需把总元素个数 totalLength 传给 Kernel 即可。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// add_custom 算子的 Tiling 数据结构
struct AddCustomTilingData {
    uint32_t totalLength;  // 总元素个数（x、y、z 元素个数相同）
};

#endif  // ADD_CUSTOM_TILING_H
