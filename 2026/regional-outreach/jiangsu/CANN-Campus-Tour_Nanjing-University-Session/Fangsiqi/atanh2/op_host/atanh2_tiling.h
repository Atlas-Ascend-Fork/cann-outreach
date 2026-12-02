#ifndef ATANH2_TILING_H
#define ATANH2_TILING_H
#include "register/tilingdata_registry.h"

// tiling data passed from host to kernel
BEGIN_TILING_DATA_DEF(Atanh2TilingData)
    TILING_DATA_FIELD(uint32_t, totalLength); // total element count
    TILING_DATA_FIELD(uint32_t, tileNum);     // tiles per AI Core
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Atanh2, Atanh2TilingData)
#endif // ATANH2_TILING_H
