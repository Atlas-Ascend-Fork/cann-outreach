#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ReluTilingData)
    TILING_DATA_FIELD_DEF(uint64_t, elements);
    TILING_DATA_FIELD_DEF(uint32_t, tileElements);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData)
}
