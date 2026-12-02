/*
 * @file relu_tiling.h
 * host 与 kernel 共用的 tiling 数据结构定义
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ReluTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 展平后的总元素数 N4 * N3 * N2 * N1
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData)
} // namespace optiling

#endif // RELU_TILING_H
