#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
/*
 * InplaceRsqrt 两级 tiling 元数据
 *
 * 一级（核间切分）：totalNum 摊平后按 coreNum 均分
 *   - 前 blockRemain_ 个核各处理 perCoreNum + 1 个元素
 * 二级（UB 内分块）：每核按 tileNum 个元素分块，尾块 tileTail 单独处理
 * 对齐：half 类型 32B 对齐 = 16 个元素（ALIGN_COUNT），尾块用 DataCopyPad 处理
 */
BEGIN_TILING_DATA_DEF(InplaceRsqrtTilingData)
    TILING_DATA_FIELD(uint32_t, totalNum);       // 4D shape 摊平后的元素总数 N4*N3*N2*N1
    TILING_DATA_FIELD(uint32_t, coreNum);        // 实际启用核数（<= 平台核数，且 <= totalNum）
    TILING_DATA_FIELD(uint32_t, perCoreNum);     // 每核基础元素数 = totalNum / coreNum
    TILING_DATA_FIELD(uint32_t, perCoreRemain);  // 余数：前 perCoreRemain 个核各多 1 元素
    TILING_DATA_FIELD(uint32_t, tileNum);        // 每次搬入 UB 的元素数（对齐 TILE_LENGTH）
    TILING_DATA_FIELD(uint32_t, alignCount);     // 对齐粒度：32B / sizeof(half) = 16
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(InplaceRsqrt, InplaceRsqrtTilingData)
} // namespace optiling

#endif // INPLACE_RSQRT_TILING_H
