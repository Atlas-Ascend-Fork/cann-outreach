/*
 * Gcd123 算子 TilingData 定义
 *
 * 字段说明:
 *   selfDim0..3   : 输入 self  的 4 维 shape [N4,N3,N2,N1]
 *   otherDim0..3  : 输入 other 的 4 维 shape [N4,N3,N2,N1]
 *   outDim0..3    : 输出 out   的 4 维 shape (broadcast 结果)
 *   outTotal      : 输出总元素数 (outDim0*outDim1*outDim2*outDim3)
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Gcd123TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, selfDim0);
  TILING_DATA_FIELD_DEF(uint32_t, selfDim1);
  TILING_DATA_FIELD_DEF(uint32_t, selfDim2);
  TILING_DATA_FIELD_DEF(uint32_t, selfDim3);
  TILING_DATA_FIELD_DEF(uint32_t, otherDim0);
  TILING_DATA_FIELD_DEF(uint32_t, otherDim1);
  TILING_DATA_FIELD_DEF(uint32_t, otherDim2);
  TILING_DATA_FIELD_DEF(uint32_t, otherDim3);
  TILING_DATA_FIELD_DEF(uint32_t, outDim0);
  TILING_DATA_FIELD_DEF(uint32_t, outDim1);
  TILING_DATA_FIELD_DEF(uint32_t, outDim2);
  TILING_DATA_FIELD_DEF(uint32_t, outDim3);
  TILING_DATA_FIELD_DEF(uint32_t, outTotal);
END_TILING_DATA_DEF;

// 注册算子 TilingData 类到对应的 Gcd123 算子
REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)
} // namespace optiling

#endif // GCD123_TILING_H
