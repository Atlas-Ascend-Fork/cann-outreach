#ifndef COURSE_RELU_TILING_H
#define COURSE_RELU_TILING_H

#include <stdint.h>

namespace relu_config {
constexpr uint32_t kElementBytes = 2;
constexpr uint32_t kAlignmentElements = 32 / kElementBytes;
constexpr uint32_t kTileElements = 4096;
static_assert(kTileElements % kAlignmentElements == 0, "Tiles must be DMA aligned");
}  // namespace relu_config

struct ReluTilingData {
    uint64_t elementCount;
    uint64_t tilesPerCore;
    uint64_t coresWithExtraTile;
};

#endif  // COURSE_RELU_TILING_H
