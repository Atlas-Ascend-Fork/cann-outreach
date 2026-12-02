/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 Tiling 数据结构定义（Host 侧与 Kernel 侧共用）
 *
 * Tiling 负责将 Host 侧的调度信息传递到 Kernel 侧。本算子只需传递
 * 总计算数据量（展平后的元素个数），Kernel 侧据此在 AI Core 之间划分数据。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（x 展平后的元素个数，z 与 x 同 shape）
};

#endif  // ADD_CUSTOM_TILING_H
