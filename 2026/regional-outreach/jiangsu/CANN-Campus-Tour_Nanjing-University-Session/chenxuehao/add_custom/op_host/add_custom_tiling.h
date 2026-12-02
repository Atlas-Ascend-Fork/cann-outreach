/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 TilingData 结构定义与注册。
 *
 * 该头文件被 Host 侧 Tiling 函数和 Kernel 侧核函数共同使用：
 * - Host 侧通过 setter 填充字段，并调用 SaveToBuffer 序列化；
 * - Kernel 侧通过 GET_TILING_DATA 宏反序列化得到同名字段。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    // x / y / z 的元素总数，即二维 shape [N2, N1] 中 N2 * N1 的结果。
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    // 实际参与计算的 AI Core 个数，由 TilingFunc 根据平台核数确定。
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);
    // 单次从 Global Memory 搬入/搬出 Local Memory 的元素个数。
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);
END_TILING_DATA_DEF;

// 将 TilingData 注册到 AddCustom 算子，Kernel 侧 GET_TILING_DATA 依赖此注册。
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
