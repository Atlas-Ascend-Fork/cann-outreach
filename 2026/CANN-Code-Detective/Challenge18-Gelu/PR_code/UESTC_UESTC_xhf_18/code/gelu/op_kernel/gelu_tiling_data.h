/*!
 * \file gelu_tiling_data.h
 * \brief Common layout for Gelu host scheduling and device buffers.
 */

#ifndef GELU_TILING_DATA_H
#define GELU_TILING_DATA_H
#include <cstdint>

struct GeluTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
};

namespace NsGelu {
constexpr int32_t BUFFER_NUM = 2;
// A full FP32 vector is also aligned for FP16 DMA and the Tanh workspace.
constexpr int64_t TILE_ALIGNMENT = 64;
constexpr int64_t MAX_TILE = 4096;
constexpr int32_t WORK_PLANES = 2;  // Polynomial and gate. FP16 also needs a promoted input.
constexpr int32_t TANH_PLANES = 1;  // Shared with the constant vector between Tanh calls.
} // namespace NsGelu
#endif
