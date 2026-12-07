#ifndef SOFTMAX_TILING_DATA_H
#define SOFTMAX_TILING_DATA_H
#include <cstdint>
// Contiguous ND input is viewed as [outer, reduce, inner].
struct SoftmaxTilingData {
    int64_t outer;
    int64_t reduce;
    int64_t inner;
    int64_t tasks;
};
#endif
