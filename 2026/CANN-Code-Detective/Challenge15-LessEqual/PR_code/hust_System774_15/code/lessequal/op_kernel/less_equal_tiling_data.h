#ifndef LESSEQUAL_TILING_DATA_H
#define LESSEQUAL_TILING_DATA_H
#include <cstdint>
constexpr int64_t LESSEQUAL_MAX_RANK = 32;
struct LessEqualTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 128;
    int64_t ubFactor = 128;
    // Zero selects the contiguous path; otherwise use broadcast strides.
    int64_t broadcastRank = 0;
    int64_t outputDims[LESSEQUAL_MAX_RANK] = {};
    int64_t x1Strides[LESSEQUAL_MAX_RANK] = {};
    int64_t x2Strides[LESSEQUAL_MAX_RANK] = {};
};
#endif
