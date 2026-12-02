/**
 * @file add_custom_tiling.h
 *
 * Tiling data definition shared by the AddCustom host and kernel code.
 *
 * The structure is intentionally a plain POD so that the same definition can
 * be included by both the host compiler and the Ascend C kernel compiler.
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    // Total number of float16 elements in the flattened [N2, N1] tensor.
    uint32_t totalLength;
    // Number of elements processed by one UB tile.
    uint32_t tileLength;
};

#endif // ADD_CUSTOM_TILING_H
