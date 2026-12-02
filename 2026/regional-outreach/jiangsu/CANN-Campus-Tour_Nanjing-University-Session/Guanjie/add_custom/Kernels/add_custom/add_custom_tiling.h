/**
 * Copyright (c) 2026.
 *
 * Tiling struct for the add_custom operator. This header is shared by the
 * host-side tiling code (add_custom_tiling.cpp) and the device kernel
 * (add_custom.cpp), so the two sides agree on the memory layout.
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "tiling/tiling_base.h"

/**
 * Host-computed tiling parameters passed to the kernel.
 */
struct TilingAdd : public TilingBase {
    uint32_t totalBytes = 0;   // total bytes to process = totalElements * elemBytes
    uint32_t blockBytes = 0;   // bytes per processing block (one block of x/y/z L1)
    uint32_t pipeDim    = 2;   // number of L1 buffers (>= 2 => double buffering)
    int32_t  dtype      = 0;   // element dtype (DataType enum value)
};

#endif  // ADD_CUSTOM_TILING_H
