/**
 * atanh operator - TilingData definition (shared by op_host and op_kernel)
 *
 * Tiling parameters computed on the host side (Tiling) and consumed by the kernel.
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AtanhTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);   // total number of elements (product of all 4 dims)
TILING_DATA_FIELD_DEF(uint32_t, blockLength);   // elements per AI core (even split; last core takes the remainder)
TILING_DATA_FIELD_DEF(uint32_t, tileLength);    // elements per tile (fits UB, aligned to 32 float16 elements)
TILING_DATA_FIELD_DEF(uint32_t, tmpBufferSize); // bytes reserved for the AscendC::Atanh advanced API temp space
END_TILING_DATA_DEF;

// Bind the TilingData class to the Atanh operator
REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)
}  // namespace optiling

#endif  // ATANH_TILING_H
