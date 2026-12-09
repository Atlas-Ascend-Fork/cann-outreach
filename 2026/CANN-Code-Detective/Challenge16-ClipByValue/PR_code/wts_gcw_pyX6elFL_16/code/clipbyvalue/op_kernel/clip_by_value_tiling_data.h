/*!
 * \file clip_by_value_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CLIP_BY_VALUE_TILING_DATA_H_
#define _CLIP_BY_VALUE_TILING_DATA_H_

#include <cstdint>

constexpr int64_t CLIP_BY_VALUE_ROWS = 8;
constexpr int64_t CLIP_BY_VALUE_COLUMNS = 2048;

struct ClipByValueTilingData {
    int64_t totalNum;
    int64_t blockFactor;
    int64_t ubFactor;
};
#endif
