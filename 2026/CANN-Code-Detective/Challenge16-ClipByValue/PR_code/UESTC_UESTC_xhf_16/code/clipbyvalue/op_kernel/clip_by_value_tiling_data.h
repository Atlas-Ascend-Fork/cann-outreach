/*!
 * \file clip_by_value_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CLIP_BY_VALUE_TILING_DATA_H_
#define _CLIP_BY_VALUE_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t CLIP_BY_VALUE_BUFFER_COUNT = 2;
constexpr uint32_t CLIP_BY_VALUE_ALIGNMENT_BYTES = 32;
struct ClipByValueTilingData {
    int64_t totalNum;
    int64_t blockFactor;
    int64_t ubFactor;
};
#endif
