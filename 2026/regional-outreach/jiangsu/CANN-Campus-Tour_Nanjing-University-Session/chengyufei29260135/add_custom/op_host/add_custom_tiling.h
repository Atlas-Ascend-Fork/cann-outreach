#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tiling_data_base.h"

namespace optiling {
// tiling 数据结构：Host 侧计算后下发到 Kernel 侧
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 数据元素总数
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个核心处理的分块数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
