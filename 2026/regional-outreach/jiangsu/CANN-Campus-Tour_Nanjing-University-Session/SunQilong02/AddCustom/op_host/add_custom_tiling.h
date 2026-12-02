/**
 * @file    add_custom_tiling.h
 * @brief   AddCustom 算子 TilingData 定义（Host / Kernel 两侧共用）
 *
 * 算子定义：
 *   - 名称：add_custom（注册名 AddCustom）
 *   - 功能：z = x + y（逐元素加法）
 *   - Shape：2 维 [N2, N1]
 *   - 数据类型：float16
 *   - 数据格式：ND
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 总计算元素个数（2D 时为 N2 * N1）
TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个核上的分块个数
END_TILING_DATA_DEF;

// 注册 tiling 数据类到 AddCustom 算子
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
