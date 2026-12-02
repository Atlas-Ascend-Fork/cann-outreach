#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
    TILING_DATA_FIELD_DEF(uint32_t, dimNum);
    TILING_DATA_FIELD_DEF_ARR(int64_t, 4, outShape);
    TILING_DATA_FIELD_DEF_ARR(int64_t, 4, selfShape);
    TILING_DATA_FIELD_DEF_ARR(int64_t, 4, otherShape);
    TILING_DATA_FIELD_DEF_ARR(int64_t, 4, selfStride);
    TILING_DATA_FIELD_DEF_ARR(int64_t, 4, otherStride);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

}  // namespace optiling

#endif  // GCD123_TILING_H
