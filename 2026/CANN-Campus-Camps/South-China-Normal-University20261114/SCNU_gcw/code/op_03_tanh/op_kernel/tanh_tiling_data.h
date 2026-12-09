/*!
 * \file tanh_tiling_data.h
 * \brief Tanh 算子 Tiling 数据结构定义
 */

#ifndef TANH_TILING_DATA_H
#define TANH_TILING_DATA_H

#include <cstdint>

struct TanhTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};

#endif // TANH_TILING_DATA_H