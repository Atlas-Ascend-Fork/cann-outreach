#ifndef SOFTMAX_TILING_DATA_H
#define SOFTMAX_TILING_DATA_H

#include <stdint.h>

// Contiguous ND input viewed as [outer, axis, inner].
struct SoftmaxTilingData {
    int64_t outer;
    int64_t axis;
    int64_t inner;
};

namespace SoftmaxLayout {
constexpr int32_t TILE = 4096;
constexpr int32_t COLUMNS = 128;
constexpr int32_t SHORT_AXIS = 8;
constexpr int32_t ROW_BATCH = 256;
}
#endif
