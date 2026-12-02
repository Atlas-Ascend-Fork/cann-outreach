/*!
 * \file relu_tiling_data.h
 * \brief Relu 算子 Tiling 数据结构（Host 侧与 Kernel 侧共用）
 */

#ifndef RELU_TILING_DATA_H
#define RELU_TILING_DATA_H

#include <cstdint>

struct ReluTilingData {
    int64_t totalNum = 0;    // 输入张量总元素数量（N4*N3*N2*N1）
    int64_t blockFactor = 1; // 每个 AI Core 处理的元素数量（多核切分）
    int64_t ubFactor = 0;    // 每次 UB 搬运算处理的元素数量（核内切分）
};

#endif // RELU_TILING_DATA_H
