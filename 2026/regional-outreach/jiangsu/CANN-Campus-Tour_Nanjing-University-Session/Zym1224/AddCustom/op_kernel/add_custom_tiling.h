/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共享）
 *
 * Tiling 负责将 Host 侧的调度信息（总数据量、分块数）传递到核函数侧执行。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（x 的总元素数，2D 形状 [N2, N1] 时为 N2 * N1）
    uint32_t tileNum;      // 每个核（Core）上的数据分块个数
};

#endif  // ADD_CUSTOM_TILING_H
