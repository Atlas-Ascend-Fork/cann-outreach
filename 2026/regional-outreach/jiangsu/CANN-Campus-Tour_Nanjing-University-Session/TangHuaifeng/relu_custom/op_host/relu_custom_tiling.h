/*
 * @file relu_custom_tiling.h
 * host 与 kernel 共用的 tiling 数据结构定义
 */
#ifndef RELU_CUSTOM_TILING_H
#define RELU_CUSTOM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 展平后的总元素数 N4*N3*N2*N1
    TILING_DATA_FIELD_DEF(uint32_t, n4);          // 原始 4 维 shape 的第 1 维
    TILING_DATA_FIELD_DEF(uint32_t, n3);          // 原始 4 维 shape 的第 2 维
    TILING_DATA_FIELD_DEF(uint32_t, n2);          // 原始 4 维 shape 的第 3 维
    TILING_DATA_FIELD_DEF(uint32_t, n1);          // 原始 4 维 shape 的第 4 维
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ReluCustom, TilingData)
} // namespace optiling

#endif // RELU_CUSTOM_TILING_H
