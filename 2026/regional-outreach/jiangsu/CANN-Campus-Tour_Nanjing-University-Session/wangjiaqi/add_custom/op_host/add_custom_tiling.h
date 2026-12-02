/*
 * add_custom —— Tiling 数据结构定义（Host 与 Kernel 共用）
 *
 * TilingData 通过宏方式定义，并在 Host 侧通过 REGISTER_TILING_DATA_CLASS 与算子类型绑定，
 * Kernel 侧入口函数中通过 GET_TILING_DATA 宏反序列化获取。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 输入张量 x 的元素总数（= 各维度乘积）
END_TILING_DATA_DEF;

// 将 TilingData 结构与算子类型 AddCustom 绑定
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
