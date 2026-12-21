/*
 * Copyright (c) 2026 CANN Outreach Contributors
 *
 * add_custom 算子 Tiling 数据结构定义
 * 数学公式: z = x + y (2D float16 ND 张量逐元素相加)
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint64_t, totalLength);   // 输入张量总元素数 (N2 * N1)，64 位防截断
    TILING_DATA_FIELD_DEF(uint64_t, formerLength);  // 前序核单核处理元素数（32B 对齐）
    TILING_DATA_FIELD_DEF(uint64_t, tailLength);    // 后序核单核处理元素数（32B 对齐基准）
    TILING_DATA_FIELD_DEF(uint32_t, formerNum);     // 分配 formerLength 的前序核数量
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);    // 单次 Tile 搬运与计算的元素数（32B 对齐）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
