#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "kernel_tiling/kernel_tiling.h"

/**
 * atanh 算子 Tiling 数据结构
 * 说明：Kernel 侧通过 GET_TILING_DATA 从 tiling buffer 中解析本结构
 */
BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD(uint32_t, totalSize);    // 输入总元素个数，即 N4*N3*N2*N1
    TILING_DATA_FIELD(uint32_t, perCoreSize);  // 每个核处理的元素个数
    TILING_DATA_FIELD(uint32_t, tileLength);   // 单个 tile 的元素个数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(atanh, AtanhTilingData)

#endif // ATANH_TILING_H
