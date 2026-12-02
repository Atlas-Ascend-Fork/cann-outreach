/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 TilingData 定义 (Host / Kernel 共用)
 */

#pragma once

#include "register/tilingdata_base.h"

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);    /* 张量元素总数 N2 * N1 */
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);     /* 每个分片的元素个数 */
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
