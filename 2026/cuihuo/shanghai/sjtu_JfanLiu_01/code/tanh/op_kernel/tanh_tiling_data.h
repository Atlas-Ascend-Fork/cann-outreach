/*!
 * \file tanh_tiling_data.h
 * \brief Tiling data for round-robin Tanh tiles.
 */

#ifndef _TANH_TILING_DATA_H_
#define _TANH_TILING_DATA_H_

#include <cstdint>

struct TanhTilingData {
    int64_t totalNum = 0;
    int64_t tileLength = 0;
    int64_t tileCount = 0;
};

#endif
