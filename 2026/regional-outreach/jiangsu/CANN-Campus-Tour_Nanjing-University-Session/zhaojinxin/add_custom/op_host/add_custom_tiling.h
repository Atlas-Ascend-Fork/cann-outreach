/*
 * add_custom_tiling.h
 *
 * Tiling data structure shared between the host (tiling function) and the
 * Ascend C kernel. The field layout MUST stay identical on both sides,
 * because the framework copies the user fields from host to device.
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "tiling/base/tiling_data_base.h"
#include "tiling/platform/platform_ascendc.h"

// Tiling parameters for the add_custom operator (z = x + y, fp16, ND, 2D).
struct AddCustomTiling : public ge::platform::TilingData {
  uint32_t totalSize;      // Total number of valid elements (n2 * n1).
  uint32_t vectorTileSize; // Number of elements processed per vector tile.
};

#endif  // ADD_CUSTOM_TILING_H
