#ifndef LEAKYRELU_TILING_DATA_H
#define LEAKYRELU_TILING_DATA_H
#include <cstdint>
struct LeakyreluTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    float negativeSlope = 0.01f;
    uint32_t reserved = 0;
};
static_assert(sizeof(LeakyreluTilingData) == 32, "Unexpected tiling layout");
#endif
