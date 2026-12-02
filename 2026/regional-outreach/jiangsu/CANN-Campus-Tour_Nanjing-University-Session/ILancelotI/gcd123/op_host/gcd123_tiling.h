// Gcd123 tiling data shared by the host tiling function and the kernel.
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, inner);
  TILING_DATA_FIELD_DEF(uint32_t, segsPerBlock);
  TILING_DATA_FIELD_DEF(uint32_t, totalSegs);
  TILING_DATA_FIELD_DEF(uint32_t, segPerCore);
  TILING_DATA_FIELD_DEF(uint32_t, leadingDims);
  TILING_DATA_FIELD_DEF(uint32_t, chunkElems);
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, outShape);
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, stride0);
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, stride1);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

}  // namespace optiling

#endif  // GCD123_TILING_H
