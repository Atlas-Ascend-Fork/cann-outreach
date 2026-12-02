#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
// AddCustom 算子的 Tiling 参数定义
BEGIN_TILING_DATA_DEF(TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 总计算数据量（元素个数）
  TILING_DATA_FIELD_DEF(uint32_t, tileLength);  // 每个分块的大小（元素个数）
END_TILING_DATA_DEF;

// 注册tiling数据到对应的算子
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
