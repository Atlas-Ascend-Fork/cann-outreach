/*!
 * \file square_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SQUARE_TILING_DATA_H_
#define _SQUARE_TILING_DATA_H_

#include <cstdint>

// N <= 10240 且前序 batch 维有限，uint32_t 足够；缩小编小 TilingData，
// 降低每个核从 GM 拷贝 TilingData 到栈的开销。
struct SquareTilingData {
    uint32_t totalNum = 0;     // 总元素数量
    uint32_t blockFactor = 1;  // 每个核处理的元素数量
    uint32_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
