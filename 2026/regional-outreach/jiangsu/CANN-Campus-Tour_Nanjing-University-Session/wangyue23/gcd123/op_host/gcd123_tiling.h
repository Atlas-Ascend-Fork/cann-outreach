/*
 * gcd123 算子 Tiling 数据结构定义。
 *
 * 本头文件由 op_host/ 与 op_kernel/ 共用；
 * Tiling 字段全部使用标量，避免数组字段在不同 CANN 版本间的兼容性问题。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);     // 参与计算的核数
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 输出元素总数 = N4*N3*N2*N1
    TILING_DATA_FIELD_DEF(uint32_t, coreRows);     // 每个核处理的输出"行"数（一行 = N1 个元素）
    TILING_DATA_FIELD_DEF(uint32_t, maxIter);      // GCD 欧几里得算法固定迭代次数
    // 输出 shape（4 维 ND 排布 [N4, N3, N2, N1]）
    TILING_DATA_FIELD_DEF(uint32_t, n4);
    TILING_DATA_FIELD_DEF(uint32_t, n3);
    TILING_DATA_FIELD_DEF(uint32_t, n2);
    TILING_DATA_FIELD_DEF(uint32_t, n1);
    // self 的有效 stride：某维被广播（该维 size == 1）时 stride 置 0，
    // 否则为该输入自身连续排布的 stride
    TILING_DATA_FIELD_DEF(uint32_t, selfS0);
    TILING_DATA_FIELD_DEF(uint32_t, selfS1);
    TILING_DATA_FIELD_DEF(uint32_t, selfS2);
    TILING_DATA_FIELD_DEF(uint32_t, selfS3);
    // other 的有效 stride
    TILING_DATA_FIELD_DEF(uint32_t, otherS0);
    TILING_DATA_FIELD_DEF(uint32_t, otherS1);
    TILING_DATA_FIELD_DEF(uint32_t, otherS2);
    TILING_DATA_FIELD_DEF(uint32_t, otherS3);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)
} // namespace optiling
#endif // GCD123_TILING_H
