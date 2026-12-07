/*!
 * \file logaddexp_tiling_data.h
 * \brief tiling data struct
 */

#ifndef LOGADDEXP_TILING_DATA_H
#define LOGADDEXP_TILING_DATA_H

#include <cstdint>

namespace LogaddexpConfig {
constexpr uint32_t kBlockBytes = 32;
constexpr uint32_t kQueueBuffers = 1;
constexpr uint32_t kBytesPerElementInUb = (3 * kQueueBuffers + 1) * sizeof(float);
constexpr int64_t kMaxTileElements = 8192;
} // namespace LogaddexpConfig

struct LogaddexpTilingData {
    int64_t totalNum = 0;     // 全张量的有效元素数
    int64_t blockFactor = 0;  // 32 字节对齐的核间步长，以元素计
    int64_t ubFactor = 0;     // 32 字节对齐的 tile 容量，以元素计
};
#endif
