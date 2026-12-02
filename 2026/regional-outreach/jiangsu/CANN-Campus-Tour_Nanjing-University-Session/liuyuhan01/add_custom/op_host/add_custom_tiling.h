/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Host-side tiling data definition for AddCustom.
 * Mirrors the plain struct in op_kernel/add_custom_tiling.h and registers the
 * tiling data class with the operator, so the graph framework can allocate and
 * serialize the tiling buffer automatically.
 */
#ifndef ADD_CUSTOM_HOST_TILING_H
#define ADD_CUSTOM_HOST_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength); // total number of elements to compute
TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // number of tiles on each AI Core
TILING_DATA_FIELD_DEF(uint32_t, tileLength);  // number of elements in each tile
END_TILING_DATA_DEF;

// Register the tiling data class with the operator type.
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
} // namespace optiling

#endif // ADD_CUSTOM_HOST_TILING_H
