#ifndef SOFTMAX_TILING_DATA_H
#define SOFTMAX_TILING_DATA_H
#include <cstdint>
struct SoftmaxTilingData { int64_t outer, axis, inner, tile, tasks; };
#endif
