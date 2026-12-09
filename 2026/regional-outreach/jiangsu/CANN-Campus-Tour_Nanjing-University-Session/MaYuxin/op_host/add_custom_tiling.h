/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义（Host 侧序列化、Kernel 侧反序列化共用）。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 输入张量总元素数（N2 * N1）
TILING_DATA_FIELD_DEF(uint32_t, coreNum);      // 并行核数
TILING_DATA_FIELD_DEF(uint32_t, tileSize);     // 每块元素数（32 的倍数）
TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个核的块数（含尾块）
END_TILING_DATA_DEF;

// 注册 Tiling 数据到对应算子
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
