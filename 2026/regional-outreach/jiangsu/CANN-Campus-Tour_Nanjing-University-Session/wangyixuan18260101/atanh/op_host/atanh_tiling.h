/**
 * @file    atanh_tiling.h
 * @brief   Atanh 算子 Tiling 数据结构定义
 *
 * 通过 BEGIN_TILING_DATA_DEF / TILING_DATA_FIELD_DEF 宏定义 TilingData 结构体，
 * 并注册到 Atanh 算子。Host 侧 TilingFunc 计算各字段后序列化写入上下文，
 * Kernel 侧通过 GET_TILING_DATA 反序列化读取，用于指导 AI Core 核间与核内切分。
 *
 * 字段说明（4 维 shape [N4, N3, N2, N1] 在 ND 格式下连续排布，统一展平为 1 维计算）：
 *   - totalLength ：输入张量元素总个数，即 N4 * N3 * N2 * N1
 *   - blockLength ：单个 AI Core 负责的元素个数（按 32B 对齐）
 *   - tileLength  ：单个 AI Core 内单次搬运/计算的元素个数（按 32B 对齐）
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 总元素个数
    TILING_DATA_FIELD_DEF(uint32_t, blockLength);  // 每核负责的元素个数
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);   // 每核单次处理的元素个数
END_TILING_DATA_DEF;

// 将 TilingData 注册到 Atanh 算子（第一个参数需与 OpDef 注册名一致）
REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)
}  // namespace optiling

#endif  // ATANH_TILING_H
