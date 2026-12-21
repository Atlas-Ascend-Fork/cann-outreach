#ifndef SOFTMAX_TILING_DATA_H
#define SOFTMAX_TILING_DATA_H
#include <stdint.h>
struct SoftmaxTilingData {
    int64_t outer;
    int64_t axis;
    int64_t inner;
    int64_t capacity;
};
#endif