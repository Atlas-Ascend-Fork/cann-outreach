/**
 * @file add_custom_tiling.h
 * @brief Tiling data definition for the add_custom operator.
 *
 * The operator treats the 2-D ND input as a contiguous flat vector.  The
 * tiling data below only carries the information required by the kernel:
 *   - totalLength : number of float16 elements in the tensor
 *   - blockLength : nominal number of elements assigned to one AI Vector core
 *   - tileLength  : number of elements processed by one UB tile
 *
 * blockLength is rounded up to a 32-byte boundary (16 float16 elements), so
 * every core starts at an aligned global-memory address.
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    TILING_DATA_FIELD_DEF(uint32_t, blockLength);
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);
END_TILING_DATA_DEF;

// Bind this tiling structure to the AddCustom operator.  The kernel side gets
// the generated instance through GET_TILING_DATA(tilingData, tiling).
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
