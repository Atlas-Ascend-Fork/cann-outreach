/**
 * \file relu_tiling.h
 * \brief Relu 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共用）
 *
 * Tiling 负责将 Host 侧的调度信息（如数据总量）传递到核函数（Kernel）侧执行。
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include <cstdint>

struct ReluTilingData {
    uint32_t totalLength; // 总元素数（4 维 shape [N4, N3, N2, N1] 的乘积）
};

#endif // RELU_TILING_H
