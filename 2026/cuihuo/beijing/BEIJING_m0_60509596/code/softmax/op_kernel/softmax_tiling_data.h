/*!
 * \file softmax_tiling_data.h
 * \brief Shared host/kernel tiling data and buffer-budget constants.
 */
#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

#include <cstdint>

namespace SoftmaxConfig {
constexpr int64_t MAX_TILE = 4096;
constexpr int64_t TILE_ALIGN = 16;
constexpr int64_t UB_RESERVE = 4096;
constexpr int64_t REDUCE_EXTRA = 256;
} // namespace SoftmaxConfig

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // Number of elements in the contiguous ND tensor.
    int64_t blockFactor = 0;  // Number of work items assigned to each AIV core.
    int64_t ubFactor = 0;     // Bounded tile capacity, in elements (16-aligned).
    int64_t reduceNum = 0;    // Length of the normalized reduction dimension.
    int64_t innerNum = 0;     // Product of dimensions after the reduction axis.
};

#endif
