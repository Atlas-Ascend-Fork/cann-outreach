#ifndef CAMP_RELU_TILING_H
#define CAMP_RELU_TILING_H

#include <cstdint>

constexpr uint32_t kReluTileElements = 2048;

// Host and kernel share the same serialized layout.
struct ReluTilingData {
    uint64_t elementCount;
};

#endif
