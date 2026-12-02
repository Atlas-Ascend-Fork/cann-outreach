/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Tiling data structure for AddCustom.
 * Shared between the host side (which fills it in TilingFunc) and the kernel
 * side (which reads it through GET_TILING_DATA).
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength; // total number of elements to compute
    uint32_t tileNum;     // number of tiles on each AI Core
    uint32_t tileLength;  // number of elements in each tile
};

#endif // ADD_CUSTOM_TILING_H
