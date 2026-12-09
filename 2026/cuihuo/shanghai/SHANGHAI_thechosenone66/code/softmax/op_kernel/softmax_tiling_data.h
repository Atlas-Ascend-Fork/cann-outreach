/*!
 * \file softmax_tiling_data.h
 * \brief Shared host/kernel tiling for an ND tensor viewed as [outer, axis, inner].
 */
#ifndef SOFTMAX_TILING_DATA_H
#define SOFTMAX_TILING_DATA_H

#include <stdint.h>

constexpr int32_t SOFTMAX_DMA_BYTES = 32;
constexpr int32_t SOFTMAX_COMPARE_LANES = 64;
constexpr int32_t SOFTMAX_COLUMN_TILE = 512;

struct SoftmaxTilingData {
    int64_t totalElements;
    int64_t axisLength;
    int64_t innerLength;
    int64_t workUnits;
    int64_t unitsPerCore;
    int64_t outerPerUnit;  // Group outer slices at GM write boundaries where needed.
    int64_t tileElements;
};
#endif
