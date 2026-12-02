/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共用）
 *
 * 说明：
 *   1. 本文件同时被 op_host/add_custom.cpp（tiling 计算与数据下发）和
 *      op_kernel/add_custom.cpp（GET_TILING_DATA 取参）包含，两侧字段必须保持一致。
 *   2. 所有字段均为 uint32_t，保证 Host 与 Kernel 侧内存布局一致。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);    // 输入张量元素总数：N2 * N1
TILING_DATA_FIELD_DEF(uint32_t, perCoreLength);  // 每个 AI Core 负责的元素数（已按 32B 对齐）
TILING_DATA_FIELD_DEF(uint32_t, tileLength);     // 单次搬运 / 计算的元素数（已按 32B 对齐）
TILING_DATA_FIELD_DEF(uint32_t, tileNum);        // 每核循环次数参考值 ceil(perCoreLength / tileLength)
TILING_DATA_FIELD_DEF(uint32_t, alignNum);       // 32B 对齐对应的元素数（float16 下为 16）
END_TILING_DATA_DEF;

// 将 tiling 数据结构注册到算子 AddCustom，Kernel 侧 GET_TILING_DATA 依赖该注册关系
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
