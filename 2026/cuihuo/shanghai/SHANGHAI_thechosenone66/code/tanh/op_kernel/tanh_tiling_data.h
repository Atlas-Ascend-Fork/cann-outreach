/*!
 * \file tanh_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _TANH_TILING_DATA_H_
#define _TANH_TILING_DATA_H_

#include <cstdint>

constexpr int64_t TANH_ALIGN_BYTES = 32;
constexpr int64_t TANH_QUEUE_DEPTH = 2;
constexpr int64_t TANH_TEMP_BYTES_PER_ELEMENT = 2 * sizeof(float);

struct TanhTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
