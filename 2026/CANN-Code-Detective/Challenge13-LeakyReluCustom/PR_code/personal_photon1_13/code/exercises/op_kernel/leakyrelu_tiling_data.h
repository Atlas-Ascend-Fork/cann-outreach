#ifndef LEAKYRELU_TILING_DATA_H
#define LEAKYRELU_TILING_DATA_H
#include <cstdint>
struct LeakyreluTilingData {
 float negativeSlope = 0.01f;
 int64_t totalNum = 0;
 int64_t blockFactor = 1;
 int64_t ubFactor = 0;
};
#endif
