/**
 * add_custom 算子 Tiling 数据结构定义
 * Host 侧填充该结构并下发，Kernel 侧通过 GET_TILING_DATA 解析
 */
#pragma once
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD(uint32_t, totalLength); // 张量元素总数（N2 * N1）
  TILING_DATA_FIELD(uint32_t, tileNum);     // 单核内部分片循环次数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

} // namespace optiling
