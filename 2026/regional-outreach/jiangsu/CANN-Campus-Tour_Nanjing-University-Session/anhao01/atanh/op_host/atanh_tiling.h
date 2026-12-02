#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// Tiling 数据结构：Host 侧填写，Kernel 侧通过 GET_TILING_DATA 解析
BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength);   // 元素总数 N4*N3*N2*N1
    TILING_DATA_FIELD(uint32_t, tileLength);    // 单次循环处理的元素数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)

#endif // ATANH_TILING_H
