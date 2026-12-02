#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD(uint32_t, totalLength, 0);  // 张量元素总数 N2 * N1
  TILING_DATA_FIELD(uint32_t, tileLength, 0);   // 单次搬运/计算的对齐块长度
  TILING_DATA_FIELD(uint32_t, tailLength, 0);   // 尾块长度（非对齐余量）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(add_custom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
