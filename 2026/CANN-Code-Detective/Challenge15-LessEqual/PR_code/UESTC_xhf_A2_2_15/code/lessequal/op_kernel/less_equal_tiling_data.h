#ifndef LESS_EQUAL_TILING_DATA_H
#define LESS_EQUAL_TILING_DATA_H

#include <cstdint>

// A whole tile aligns both input types to 256 bytes and the packed mask to 32 bytes.
constexpr int64_t LESS_EQUAL_TILE_ELEMENTS = 256;

struct LessEqualTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
};
#endif
