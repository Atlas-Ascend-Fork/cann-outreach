#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

BEGIN_TILING_DATA_DEF(AtanhTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
TILING_DATA_FIELD_DEF(uint32_t, tileLength);
TILING_DATA_FIELD_DEF(uint32_t, tileNum);
TILING_DATA_FIELD_DEF(uint32_t, tilesPerCore);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)

#endif  // ATANH_TILING_H
