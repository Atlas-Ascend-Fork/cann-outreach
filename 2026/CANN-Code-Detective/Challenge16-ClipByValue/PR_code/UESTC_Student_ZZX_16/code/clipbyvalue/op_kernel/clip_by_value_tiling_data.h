#ifndef CLIP_BY_VALUE_TILING_DATA_H
#define CLIP_BY_VALUE_TILING_DATA_H

#include <cstdint>

struct ClipByValueTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
};

namespace ClipByValueConfig {
constexpr int64_t kCopyAlignment = 32;
constexpr int64_t kMaxTileElements = 4096;
constexpr int32_t kQueueDepth = 2;
constexpr int64_t kTensorQueueCount = 4;
}

#endif
