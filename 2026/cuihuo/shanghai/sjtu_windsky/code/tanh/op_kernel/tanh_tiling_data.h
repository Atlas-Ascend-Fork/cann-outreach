/*!
 * \file tanh_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _TANH_TILING_DATA_H_
#define _TANH_TILING_DATA_H_

#include <stdint.h>

constexpr int64_t TANH_MAX_TILE = 2048;
constexpr int64_t TANH_FLOAT_BUFFERS = 4;
constexpr int64_t TANH_QUEUE_DEPTH = 2;

struct TanhTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
