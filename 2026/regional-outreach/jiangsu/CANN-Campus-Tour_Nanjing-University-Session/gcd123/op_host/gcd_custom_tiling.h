/**
 * @file gcd_custom_tiling.h
 *
 * gcd123 算子 Tiling 参数定义（Host 侧与 Kernel 侧共用）
 */
#ifndef GCD_CUSTOM_TILING_H
#define GCD_CUSTOM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
// 广播后的输出 shape [N4, N3, N2, N1]
TILING_DATA_FIELD_DEF(uint32_t, outDim0);
TILING_DATA_FIELD_DEF(uint32_t, outDim1);
TILING_DATA_FIELD_DEF(uint32_t, outDim2);
TILING_DATA_FIELD_DEF(uint32_t, outDim3);
// 输出总行数（outDim0*outDim1*outDim2）与每核处理的行数
TILING_DATA_FIELD_DEF(uint32_t, rowNum);
TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);
// self 在 4 维广播语义下的元素步长（广播维步长为 0）
TILING_DATA_FIELD_DEF(uint32_t, selfStride0);
TILING_DATA_FIELD_DEF(uint32_t, selfStride1);
TILING_DATA_FIELD_DEF(uint32_t, selfStride2);
TILING_DATA_FIELD_DEF(uint32_t, selfStride3);
// other 在 4 维广播语义下的元素步长（广播维步长为 0）
TILING_DATA_FIELD_DEF(uint32_t, otherStride0);
TILING_DATA_FIELD_DEF(uint32_t, otherStride1);
TILING_DATA_FIELD_DEF(uint32_t, otherStride2);
TILING_DATA_FIELD_DEF(uint32_t, otherStride3);
END_TILING_DATA_DEF;

// 注册 tiling 数据到对应的算子
REGISTER_TILING_DATA_CLASS(Gcd123, TilingData)
} // namespace optiling
#endif // GCD_CUSTOM_TILING_H
