/**
 * @file add_custom_tiling.h
 *
 * add_custom 算子 Tiling 数据结构定义
 * （Host 侧 Tiling 实现与 Kernel 侧 GET_TILING_DATA 读取共用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 待处理数据总长度（元素个数，N2 * N1）
TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 每个 Core 切分的数据块个数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
