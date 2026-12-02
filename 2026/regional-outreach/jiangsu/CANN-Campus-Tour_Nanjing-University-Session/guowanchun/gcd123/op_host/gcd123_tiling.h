/**
 * @file gcd123_tiling.h
 * @brief Gcd123 算子的 TilingData 结构定义（Host 侧与 Kernel 侧共用）
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "op_tiling/base_tiling.h"

constexpr uint32_t GCD123_DIM_NUM = 4; // 算子输入输出固定为 4 维 [N4, N3, N2, N1]

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD(uint32_t, totalNum);   // 广播后输出总元素个数
    TILING_DATA_FIELD(uint32_t, blockDim);   // 参与计算的 AI Core 个数
    TILING_DATA_FIELD_ARRAY(TILING_DATA_FIELD_DEF(uint32_t, GCD123_DIM_NUM), selfDims);     // self 的 shape
    TILING_DATA_FIELD_ARRAY(TILING_DATA_FIELD_DEF(uint32_t, GCD123_DIM_NUM), otherDims);    // other 的 shape
    TILING_DATA_FIELD_ARRAY(TILING_DATA_FIELD_DEF(uint32_t, GCD123_DIM_NUM), selfStrides);  // self 广播索引步长（元素数）
    TILING_DATA_FIELD_ARRAY(TILING_DATA_FIELD_DEF(uint32_t, GCD123_DIM_NUM), otherStrides); // other 广播索引步长（元素数）
END_TILING_DATA_DEF

#endif // GCD123_TILING_H
