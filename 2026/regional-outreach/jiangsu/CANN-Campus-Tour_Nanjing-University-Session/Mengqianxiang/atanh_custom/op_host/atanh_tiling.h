// atanh 算子 tiling 数据定义（host 与 device 共用）
#pragma once
#include "kernel_tiling/kernel_tiling.h"

BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);   // 拍平后总元素数 N4*N3*N2*N1
TILING_DATA_END_DEF;
