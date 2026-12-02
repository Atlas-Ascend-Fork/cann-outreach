/**
 * @file gcd123_tiling.h
 * @brief gcd123 算子 TilingData 定义（Host / Kernel 共用）
 */
#ifndef OPS_CUSTOM_OPS_GCD123_TILING_H
#define OPS_CUSTOM_OPS_GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
  TILING_DATA_FIELD(uint32_t, totalNum, 0);        // Broadcast 后输出张量的总元素数
  TILING_DATA_FIELD_ARRAY(uint32_t, selfDim, 4);   // self 各维大小 [N4, N3, N2, N1]
  TILING_DATA_FIELD_ARRAY(uint32_t, otherDim, 4);  // other 各维大小
  TILING_DATA_FIELD_ARRAY(uint32_t, outDim, 4);    // 输出各维大小（Broadcast 结果）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

}  // namespace optiling

#endif  // OPS_CUSTOM_OPS_GCD123_TILING_H
