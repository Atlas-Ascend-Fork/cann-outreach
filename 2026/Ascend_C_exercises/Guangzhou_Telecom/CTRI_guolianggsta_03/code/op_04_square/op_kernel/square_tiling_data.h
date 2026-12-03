/*!
 * \file square_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SQUARE_TILING_DATA_H_
#define _SQUARE_TILING_DATA_H_

// Host tiling 与 kernel 必须使用同一个队列深度，避免 UB 预算不一致。
constexpr int SQUARE_BUFFER_NUM = 2;

struct SquareTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
