/**
 * @file gcd123_tiling.h
 *
 * TilingData definition for the Gcd123 operator.
 *
 * This header is shared by the host side (op_host/gcd123.cpp) and the kernel
 * side (op_kernel/gcd123.cpp):
 *   - the host fills the fields in TilingFunc and serializes them with
 *     SaveToBuffer;
 *   - the kernel deserializes them with GET_TILING_DATA and reads them back
 *     as plain members (tilingData.totalLength, tilingData.selfShape, ...).
 *
 * All shapes are 4-dimensional [N4, N3, N2, N1] in ND format (last dimension
 * fastest). selfShape and otherShape must satisfy the standard (NumPy-style)
 * broadcast relation; outShape is the broadcast result of the two, and
 * totalLength is the number of elements of outShape.
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

// Number of tensor dimensions handled by this operator.
constexpr uint32_t GCD123_NDIM = 4;

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
TILING_DATA_FIELD_DEF(int64_t, selfLength);
TILING_DATA_FIELD_DEF(int64_t, otherLength);
TILING_DATA_FIELD_DEF(int64_t, totalLength);
TILING_DATA_FIELD_DEF_ARR(int64_t, 4, selfShape);
TILING_DATA_FIELD_DEF_ARR(int64_t, 4, otherShape);
TILING_DATA_FIELD_DEF_ARR(int64_t, 4, outShape);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(gcd123, Gcd123TilingData)

} // namespace optiling

#endif // GCD123_TILING_H
