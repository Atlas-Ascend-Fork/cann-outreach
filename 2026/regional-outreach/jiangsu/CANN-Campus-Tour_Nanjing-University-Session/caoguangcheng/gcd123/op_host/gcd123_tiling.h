/**
 * gcd123 算子 Tiling 数据结构定义
 *
 * 说明：字段按声明顺序依次打包进 RawTilingData，
 * Kernel 侧按相同顺序解析（见 op_kernel/gcd123.cpp 中 Gcd123TilingLayout）。
 */
#ifndef OPS_GCD123_TILING_H
#define OPS_GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace ops {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD(uint32_t, blockDim);        // 实际使用的 AI Vector Core 数
    TILING_DATA_FIELD(uint32_t, totalNum);        // Broadcast 后输出元素总数
    TILING_DATA_FIELD(uint32_t, rows);            // 输出行数 = n4 * n3 * n2
    // 输出 Shape 的 4 个维度 [N4, N3, N2, N1]
    TILING_DATA_FIELD(uint32_t, n4);
    TILING_DATA_FIELD(uint32_t, n3);
    TILING_DATA_FIELD(uint32_t, n2);
    TILING_DATA_FIELD(uint32_t, n1);
    // self 的 4 维 Shape（右对齐到 4 维）
    TILING_DATA_FIELD(uint32_t, selfN4);
    TILING_DATA_FIELD(uint32_t, selfN3);
    TILING_DATA_FIELD(uint32_t, selfN2);
    TILING_DATA_FIELD(uint32_t, selfN1);
    // other 的 4 维 Shape（右对齐到 4 维）
    TILING_DATA_FIELD(uint32_t, otherN4);
    TILING_DATA_FIELD(uint32_t, otherN3);
    TILING_DATA_FIELD(uint32_t, otherN2);
    TILING_DATA_FIELD(uint32_t, otherN1);
    // self 按元素计的行偏移步长（对应维度为 1 时为 0，即广播）
    TILING_DATA_FIELD(uint64_t, selfStride4);
    TILING_DATA_FIELD(uint64_t, selfStride3);
    TILING_DATA_FIELD(uint64_t, selfStride2);
    // other 按元素计的行偏移步长
    TILING_DATA_FIELD(uint64_t, otherStride4);
    TILING_DATA_FIELD(uint64_t, otherStride3);
    TILING_DATA_FIELD(uint64_t, otherStride2);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

} // namespace ops

#endif // OPS_GCD123_TILING_H
