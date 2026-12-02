/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 Tiling 结构体定义（Host 侧与 Kernel 侧共用）
 *
 * Host 侧在 Tiling 阶段计算并填充该结构体，Kernel 侧通过
 * GET_TILING_DATA 宏读取，作为多核切分的依据。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子 Tiling 数据结构
 */
struct AddCustomTilingData {
    uint32_t totalLength;  ///< 待处理数据总元素个数（N2 * N1）
};

#endif  // ADD_CUSTOM_TILING_H
