/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t outer;
    int64_t axis;
    int64_t inner;
    int64_t blockFactor; // Rows or inner tiles per core.
    int64_t ubFactor;    // Elements per UB tile.
};
#endif
