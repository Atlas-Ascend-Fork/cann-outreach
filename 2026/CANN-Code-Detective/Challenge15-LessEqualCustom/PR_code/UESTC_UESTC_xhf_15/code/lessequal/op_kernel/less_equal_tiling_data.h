/*!
 * \file less_equal_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LESSEQUAL_TILING_DATA_H_
#define _LESSEQUAL_TILING_DATA_H_

#include <cstdint>

// 128 elements cover the largest comparison repeat and align byte output slices.
constexpr int64_t LESS_EQUAL_VECTOR_ALIGN = 128;
struct LessEqualTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
