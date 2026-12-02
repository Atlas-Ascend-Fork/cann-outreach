// op_host/atanh_tiling.h : Tiling 数据结构定义
#pragma once
#include "register/tilingdata_base.h"

BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength);  // 总元素数 N4*N3*N2*N1
    TILING_DATA_FIELD(uint32_t, tileNum);      // 每个 core 内分块次数
END_TILING_DATA_DEF()

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)
