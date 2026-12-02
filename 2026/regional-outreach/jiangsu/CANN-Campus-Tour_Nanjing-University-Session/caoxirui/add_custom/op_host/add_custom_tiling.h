/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 Tiling 数据结构定义（Host / Kernel 共享）
 *
 * 本文件定义 AddCustom 算子的 TilingData 结构体，并通过 CANN 的 Tiling 注册机制
 * 将该结构体关联到 "AddCustom" 算子上：
 *   - Host 侧 (op_host/add_custom.cpp) 负责根据输入 shape 计算切分参数、填充并
 *     序列化该结构体；
 *   - Kernel 侧 (op_kernel/add_custom.cpp) 通过 GET_TILING_DATA 宏反序列化得到
 *     该结构体实例，从而读取 Host 侧计算的切分参数。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

/**
 * AddCustom 算子的 Tiling 数据结构
 *
 * AddCustom 是逐元素算子 (z = x + y)，对 2 维 shape [N2, N1] 可整体展平为
 * N2 * N1 个元素进行 1 维切分。
 *
 * - totalLength : 待计算数据的总元素个数 (即 N2 * N1)
 * - tileNum     : 每个 AI Core 上数据的分块个数
 */
BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 待计算数据的总元素个数
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 每个 AI Core 上数据的分块个数
END_TILING_DATA_DEF;

// 将 TilingData 结构体注册到 AddCustom 算子，Kernel 侧即可通过 GET_TILING_DATA 获取
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
