#ifndef SOFTMAX_TILING_DATA_H_
#define SOFTMAX_TILING_DATA_H_

#include <stdint.h>

struct SoftmaxTilingData {
    uint64_t totalNum;
    uint64_t axisLength;
    uint64_t innerLength;
    uint64_t taskCount;
    uint32_t tileLength;
};

#endif
