#pragma once

#include "demo_host.h"
#include "../op_kernel/tiling_config.h"

namespace add_host {
using Shape = std::array<uint64_t, 2>;

struct LaunchPlan {
    uint64_t count;
    uint32_t blocks;
};

inline LaunchPlan MakeLaunchPlan(const Shape& xShape, const Shape& yShape)
{
    if (xShape != yShape) {
        throw std::invalid_argument("x and y must have the same 2D shape");
    }
    const uint64_t count = demo::NumElements(xShape);
    const uint64_t tilesNeeded = count / tiles::kElements + (count % tiles::kElements != 0);
    constexpr uint32_t maxBlocks = 8;
    return {count, static_cast<uint32_t>(std::min<uint64_t>(maxBlocks, tilesNeeded))};
}
} // namespace add_host
