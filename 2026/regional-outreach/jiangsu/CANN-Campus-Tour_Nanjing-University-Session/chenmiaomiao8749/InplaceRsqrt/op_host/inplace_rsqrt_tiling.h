/**
 * @file inplace_rsqrt_tiling.h
 *
 * InplaceRsqrt Tiling 数据结构定义(宏定义方式, 由 Host 侧注册)
 */
#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(InplaceRsqrtTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalNum); // 总元素数 N4*N3*N2*N1 (128 的倍数)
END_TILING_DATA_DEF;

// 注册算子 tiling data 类到对应的 InplaceRsqrt 算子
REGISTER_TILING_DATA_CLASS(InplaceRsqrt, InplaceRsqrtTilingData)
} // namespace optiling
#endif // INPLACE_RSQRT_TILING_H
