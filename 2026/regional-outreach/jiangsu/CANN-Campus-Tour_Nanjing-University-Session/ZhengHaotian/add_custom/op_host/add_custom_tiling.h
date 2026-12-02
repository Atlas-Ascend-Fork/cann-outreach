/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * add_custom operator Tiling data definition (Host side).
 *   totalLength : total number of elements to compute (flattened tensor size)
 *   tileNum     : number of tiles each AI Core processes
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// Tiling data definition: totalLength (total computation data volume), tileNum (tiles per core)
BEGIN_TILING_DATA_DEF(TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);
END_TILING_DATA_DEF;

// Register the tiling data class to the operator. The first argument must match the op name: add_custom
REGISTER_TILING_DATA_CLASS(add_custom, TilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
