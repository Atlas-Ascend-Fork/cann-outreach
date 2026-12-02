/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * @file gcd123_tiling.h
 *
 * @brief gcd123 算子 Tiling 数据结构定义 (Host 侧与 Kernel 侧共用)
 *
 * 切分策略说明:
 *   - 按输出 (self 与 other 广播后) 张量的总元素数 totalLength 在多个 AI Core 间切分;
 *   - 每个 AI Core 负责输出线性索引上一段连续区间 (行主序, 最内维为第 4 维);
 *   - Kernel 侧根据 self/other 各自的 4 维 shape 做 Broadcast 索引映射, 逐元素求 GCD。
 */
#ifndef OP_HOST_GCD123_TILING_H
#define OP_HOST_GCD123_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    // 输出 (广播后) 4 维 shape: [outDim0, outDim1, outDim2, outDim3]
    TILING_DATA_FIELD_DEF(uint32_t, outDim0);
    TILING_DATA_FIELD_DEF(uint32_t, outDim1);
    TILING_DATA_FIELD_DEF(uint32_t, outDim2);
    TILING_DATA_FIELD_DEF(uint32_t, outDim3);
    // 输入 self 的 4 维 shape
    TILING_DATA_FIELD_DEF(uint32_t, selfDim0);
    TILING_DATA_FIELD_DEF(uint32_t, selfDim1);
    TILING_DATA_FIELD_DEF(uint32_t, selfDim2);
    TILING_DATA_FIELD_DEF(uint32_t, selfDim3);
    // 输入 other 的 4 维 shape
    TILING_DATA_FIELD_DEF(uint32_t, otherDim0);
    TILING_DATA_FIELD_DEF(uint32_t, otherDim1);
    TILING_DATA_FIELD_DEF(uint32_t, otherDim2);
    TILING_DATA_FIELD_DEF(uint32_t, otherDim3);
    // AI Core 切分参数
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 输出总元素数
    TILING_DATA_FIELD_DEF(uint32_t, blockNum);    // 参与计算的 AI Core 数
    TILING_DATA_FIELD_DEF(uint32_t, numPerCore);  // 每个 AI Core 处理的输出元素数 (最后一个 Core 除外)
    TILING_DATA_FIELD_DEF(uint32_t, tailNum);     // 最后一个 AI Core 处理的输出元素数
END_TILING_DATA_DEF;

// 注册 Tiling 数据类到对应的算子
REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

} // namespace optiling

#endif // OP_HOST_GCD123_TILING_H
