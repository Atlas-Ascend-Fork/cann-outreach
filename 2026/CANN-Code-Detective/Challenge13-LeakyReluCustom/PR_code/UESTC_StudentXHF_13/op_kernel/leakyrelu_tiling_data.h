#ifndef LEAKYRELU_TILING_DATA_H
#define LEAKYRELU_TILING_DATA_H
#include <cstdint>
struct LeakyreluTilingData {
    uint32_t totalLength;
    uint32_t tileNum;
    float negativeSlope;
};
#endif
