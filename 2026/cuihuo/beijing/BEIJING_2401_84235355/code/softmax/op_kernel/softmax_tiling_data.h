#ifndef SOFTMAX_TILING_DATA_H
#define SOFTMAX_TILING_DATA_H

#include <cstdint>

struct SoftmaxTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
    int64_t axisSize = 0;
    int64_t innerSize = 1;
};

#endif
