#ifndef _LOGADDEXP_TILING_DATA_H_
#define _LOGADDEXP_TILING_DATA_H_

#include <cstdint>

namespace NsLogaddexpMeta {
constexpr uint64_t kTotalMask = 0xFFFFFULL;
constexpr uint32_t kBfShift = 20U;
constexpr uint64_t kBfMask = 0xFFFFULL;
constexpr uint32_t kStrideShift = 36U;
constexpr uint64_t kStrideMask = 0xFFFFULL;
constexpr uint32_t kAuxShift = 52U;
constexpr uint64_t kAuxMask = 0xFFFULL;
constexpr uint64_t kS6TotalMask = 0xFFFFFFFULL;
constexpr uint32_t kS6BfShift = 28U;
constexpr uint64_t kS6BfMask = 0xFFFFFULL;
constexpr uint32_t kS6FtShift = 48U;
constexpr uint64_t kS6FtMask = 0xFFULL;
constexpr uint32_t kS6UbfShift = 56U;
constexpr uint64_t kS6UbfMask = 0xFFULL;
}

struct LogaddexpTilingData {
    uint64_t packedSmall;
    uint64_t totalNum;
    uint64_t blockFactor;
    uint64_t fallbackCfg;
};

#endif
