/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 Tiling 数据结构定义（Host 侧）。
 *
 * 通过 BEGIN_TILING_DATA_DEF / REGISTER_TILING_DATA_CLASS 注册 tiling 结构，
 * 编译算子时框架会依据该注册信息生成 Kernel 侧可见的 tiling 头文件，
 * Kernel 中即可使用 GET_TILING_DATA(tilingData, tiling) 读取本结构。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
// 元素总数：N2 * N1
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
// 单个 AI Core 负责的元素个数上限（已按 16 个 float16 元素对齐）
TILING_DATA_FIELD_DEF(uint32_t, perCoreLength);
// 单次循环搬运并计算的元素个数（已按 16 个 float16 元素对齐）
TILING_DATA_FIELD_DEF(uint32_t, tileLength);
// 单个 AI Core 上最多循环的次数，末次循环长度可能小于 tileLength
TILING_DATA_FIELD_DEF(uint32_t, tileNum);
END_TILING_DATA_DEF;

// 将 tiling 结构注册到算子 AddCustom，供框架序列化/反序列化使用
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
