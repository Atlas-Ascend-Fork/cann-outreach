/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 总计算数据量（N2 * N1）
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 每个核上总计算数据分块个数
END_TILING_DATA_DEF;

// 将 Tiling 数据注册到对应的算子
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
