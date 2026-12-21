/**
 * add_custom_tiling.h
 *
 * AddCustom 算子 Tiling 数据结构定义。
 * 该头文件由 Host 侧 Tiling 实现与 Kernel 侧核函数共同引用，
 * 用于在两侧之间传递切分参数。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
// AddCustom 算子使用的 Tiling 参数：
// totalLength: 输入张量的总元素个数（2 维 shape 展平后的长度，如 [N2, N1] => N2 * N1）
// coreNum:     本次调使用的核数
// perCoreNum:  每个核分到的元素个数（前 coreNum-1 个核相同，最后一个核为余数）
// tileNum:     每个核上的分块个数（最后一块可能不足 tileLength，由核函数用 mask 处理）
// tileLength:  单块最大元素个数（编译期常量，与核函数中 TILE_LENGTH 一致）
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, perCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, tileNum);
TILING_DATA_FIELD_DEF(uint32_t, tileLength);
END_TILING_DATA_DEF;

// 注册 Tiling 数据到 AddCustom 算子
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H