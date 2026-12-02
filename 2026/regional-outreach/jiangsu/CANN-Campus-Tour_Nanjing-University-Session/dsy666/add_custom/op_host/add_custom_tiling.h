/*
 * @file add_custom_tiling.h
 * host 与 kernel 共用的 tiling 数据结构定义
 * 算子: add_custom, z = x + y (float16, ND, [N2, N1])
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 展平后的总元素数 N2 * N1
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
