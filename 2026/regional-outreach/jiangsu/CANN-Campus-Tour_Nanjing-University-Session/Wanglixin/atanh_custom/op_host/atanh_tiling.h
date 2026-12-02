#ifndef ATANH_TILING_H
#define ATANH_TILING_H
#include "kernel_tiling/kernel_tiling.h"

BEGIN_TILING_DATA_DEF(AtanhTilingData)
  TILING_DATA_FIELD(uint32_t, totalLength); // 输入张量元素总数 (N4*N3*N2*N1)
  TILING_DATA_FIELD(uint32_t, tileNum);     // 每核循环切分次数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)

#endif // ATANH_TILING_H
