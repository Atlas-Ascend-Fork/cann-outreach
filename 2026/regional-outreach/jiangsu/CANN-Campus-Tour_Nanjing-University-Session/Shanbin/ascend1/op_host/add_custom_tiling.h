#pragma once
#include "register/tilingdata_base.h"

BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, size);  // 张量元素总数
END_TILING_DATA_DEF;
