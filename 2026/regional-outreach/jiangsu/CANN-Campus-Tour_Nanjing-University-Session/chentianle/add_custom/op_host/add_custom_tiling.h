/**
 * add_custom 算子 Tiling 数据结构定义（Host 侧 / Device 侧共用）
 *
 * BEGIN_TILING_DATA_DEF / REGISTER_TILING_DATA_CLASS 宏由 CANN 提供，
 * 编译时会自动生成 Get/Set/SaveToBuffer 等接口。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength) // 张量元素总数 = N2 * N1
    TILING_DATA_FIELD_DEF(uint32_t, tileLength)  // 每个分片（tile）处理的元素个数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

#endif // ADD_CUSTOM_TILING_H
