/**
 * @file add_custom_tiling.h
 * @brief Host-side tiling constants for the add_custom operator.
 */

#ifndef ADD_CUSTOM_HOST_TILING_H
#define ADD_CUSTOM_HOST_TILING_H

#include <cstdint>

// The POD tiling layout is shared by Host and Kernel. It is kept in op_kernel/
// because only files in that directory are packaged for online kernel builds.
#include "../op_kernel/add_custom_tiling.h"

namespace optiling {
// A small operator must not occupy all available vector cores. Eight blocks is a
// good default for the A2/A3/310B products supported by this project.
constexpr uint32_t kMaxBlockDim = 8U;
// Elements processed by one vector tile. 4096 half elements equal 8 KiB.
constexpr uint32_t kDefaultTileLength = 4096U;
// A core receives work only when there is a meaningful amount of data for it.
constexpr uint64_t kMinElementsPerBlock = 2048ULL;
// 32 bytes / sizeof(float16) == 16 elements. Both local copies and vector
// instructions are promoted to this boundary; the final bytes copied to GM are
// always the exact, unpadded element count.
constexpr uint32_t kAlignElements = 16U;
} // namespace optiling

#endif // ADD_CUSTOM_HOST_TILING_H
