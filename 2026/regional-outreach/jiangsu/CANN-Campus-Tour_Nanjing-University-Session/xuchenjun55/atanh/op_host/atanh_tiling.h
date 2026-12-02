#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);           // N4*N3*N2*N1, flattened length
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);            // standard tile length, 32B-aligned (16 fp16)
    TILING_DATA_FIELD_DEF(uint32_t, formerNum);             // cores that process formerLength elements
    TILING_DATA_FIELD_DEF(uint32_t, formerLength);          // element count on former cores
    TILING_DATA_FIELD_DEF(uint32_t, tailLength);            // element count on tail cores
    TILING_DATA_FIELD_DEF(uint32_t, formerTileNum);         // tile count on a former core
    TILING_DATA_FIELD_DEF(uint32_t, tailTileNum);           // tile count on a tail core
    TILING_DATA_FIELD_DEF(uint32_t, formerLastTileLength);  // leftover tile on a former core
    TILING_DATA_FIELD_DEF(uint32_t, tailLastTileLength);    // leftover tile on a tail core
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)
}  // namespace optiling

#endif  // ATANH_TILING_H
