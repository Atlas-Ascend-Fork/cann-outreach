/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-Open-Software-License-2.0
 *
 * Shared tiling data for the add_custom operator.
 * The host fills this struct and copies it into the raw tiling buffer;
 * the kernel reads it through a GM pointer cast. Keeping a plain struct
 * makes the layout identical on host, kernel and the CPU-debug test.
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength; // total element count of the flattened [N2, N1] tensor
    uint32_t tileNum;     // number of double-buffered tile pairs handled per core
};

#endif // ADD_CUSTOM_TILING_H