#ifndef OPS_CUSTOM_GCD123_TILING_H
#define OPS_CUSTOM_GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// gcd123 算子 tiling 数据：
// 输出 shape（4 维广播后）、两输入在 4 维下的广播步长（以元素为单位）、输出元素总数
BEGIN_TILING_DATA_DEF(TilingDataForGcd123)
  TILING_DATA_FIELD(uint64_t, totalNum);
  TILING_DATA_FIELD(uint64_t, outDim0);
  TILING_DATA_FIELD(uint64_t, outDim1);
  TILING_DATA_FIELD(uint64_t, outDim2);
  TILING_DATA_FIELD(uint64_t, outDim3);
  TILING_DATA_FIELD(uint64_t, selfStride0);
  TILING_DATA_FIELD(uint64_t, selfStride1);
  TILING_DATA_FIELD(uint64_t, selfStride2);
  TILING_DATA_FIELD(uint64_t, selfStride3);
  TILING_DATA_FIELD(uint64_t, otherStride0);
  TILING_DATA_FIELD(uint64_t, otherStride1);
  TILING_DATA_FIELD(uint64_t, otherStride2);
  TILING_DATA_FIELD(uint64_t, otherStride3);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS("Gcd123", TilingDataForGcd123)
} // namespace optiling

#endif // OPS_CUSTOM_GCD123_TILING_H
