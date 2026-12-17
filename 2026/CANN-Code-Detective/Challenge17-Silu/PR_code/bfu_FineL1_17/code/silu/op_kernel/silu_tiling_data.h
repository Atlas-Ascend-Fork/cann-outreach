/*!
 * \file silu_tiling_data.h
 * \brief Silu tiling data struct
 */

#ifndef _SILU_TILING_DATA_H_
#define _SILU_TILING_DATA_H_

#include <cstdint>

// Performance tuning knobs for the fixed (8, 2048) workload.
// Target elements per block controls the number of launched AIV blocks:
//   256 -> up to all available AIV cores; 512 -> about 32 blocks;
//   1024 -> about 16 blocks; 2048 -> about 8 blocks; 4096 -> about 4 blocks.
#ifndef SILU_TARGET_BLOCK_ELEMS
#define SILU_TARGET_BLOCK_ELEMS 512
#endif

// Keep 0 as the default for the one-tile-per-block path. Set to 1 to test
// double buffering; then each block is split into multiple SILU_TILE_ELEMS tiles.
#ifndef SILU_USE_DOUBLE_BUFFER
#define SILU_USE_DOUBLE_BUFFER 0
#endif

#ifndef SILU_TILE_ELEMS
#define SILU_TILE_ELEMS 256
#endif

constexpr uint32_t SILU_BUFFER_NUM = SILU_USE_DOUBLE_BUFFER ? 2U : 1U;

struct SiluTilingData {
    uint32_t totalNum = 0;          // Total number of elements.
    uint32_t blockFactor = 1;       // Number of elements assigned to each block.
    uint32_t ubFactor = 0;          // Number of elements processed by one UB tile.
    uint32_t tmpBufferSize = 0;     // Temporary buffer size required by Sigmoid, in bytes.
};

#endif // _SILU_TILING_DATA_H_
