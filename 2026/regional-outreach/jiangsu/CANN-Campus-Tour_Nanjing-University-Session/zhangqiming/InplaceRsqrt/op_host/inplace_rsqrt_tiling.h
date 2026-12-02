#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// Host 侧传递给 Kernel 侧的调度参数
BEGIN_TILING_DATA_DEF(InplaceRsqrtTilingData)
  TILING_DATA_FIELD(uint32_t, totalLength)  // 4 维形状元素总数 N4*N3*N2*N1
  TILING_DATA_FIELD(uint32_t, tileNum)      // 每次向量化搬运/计算的元素个数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(InplaceRsqrt, InplaceRsqrtTilingData)
}  // namespace optiling

#endif  // INPLACE_RSQRT_TILING_H
