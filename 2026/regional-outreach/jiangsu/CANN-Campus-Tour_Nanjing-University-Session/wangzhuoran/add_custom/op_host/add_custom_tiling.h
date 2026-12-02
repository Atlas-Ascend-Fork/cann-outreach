/*
 * add_custom operator - Tiling data structure definition.
 *
 * This header is shared by the host (Tiling implementation) and the kernel
 * (GET_TILING_DATA). It declares the tiling fields exchanged between the two
 * sides and registers the tiling class with the AddCustom operator.
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
  // total number of elements to compute (product of all shape dims)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);
  // number of tiles per AI core
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);
END_TILING_DATA_DEF;

// Register the tiling data class for the AddCustom operator.
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling
#endif // ADD_CUSTOM_TILING_H
