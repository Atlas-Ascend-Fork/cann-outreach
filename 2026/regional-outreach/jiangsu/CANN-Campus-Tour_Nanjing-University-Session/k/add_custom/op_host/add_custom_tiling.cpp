/**
 * @file add_custom_tiling.cpp
 * @brief Host-side tiling computation for add_custom operator
 *
 * UB (Unified Buffer) per AI core is 32 KB.
 * We reserve 8 KB per tensor slot, so 3 tensors (x, y, z) fit in 24 KB.
 */
#include "add_custom_tiling.h"

namespace {

/// UB capacity of one AI core (bytes)
constexpr uint32_t UB_CAPACITY_BYTES = 32u * 1024u;

/// Bytes reserved per tensor per iteration.
/// 3 tensors × 8 KB = 24 KB  <  UB_CAPACITY_BYTES (32 KB)  ✓
constexpr uint32_t BLOCK_BYTES = 8u * 1024u;

}  // namespace

void AddCustomComputeTiling(AddTilingData *tiling, uint32_t totalBytes)
{
    if (tiling == nullptr) {
        return;
    }

    if (totalBytes == 0) {
        tiling->totalBytes  = 0;
        tiling->blockBytes  = 0;
        tiling->blockNum    = 0;
        tiling->remainBytes = 0;
        return;
    }

    tiling->totalBytes = totalBytes;

    if (totalBytes <= BLOCK_BYTES) {
        // Small tensor: process in one shot
        tiling->blockBytes  = totalBytes;
        tiling->blockNum    = 1;
        tiling->remainBytes = 0;
    } else {
        tiling->blockBytes  = BLOCK_BYTES;
        tiling->blockNum    = totalBytes / BLOCK_BYTES;
        tiling->remainBytes = totalBytes % BLOCK_BYTES;
    }
}
