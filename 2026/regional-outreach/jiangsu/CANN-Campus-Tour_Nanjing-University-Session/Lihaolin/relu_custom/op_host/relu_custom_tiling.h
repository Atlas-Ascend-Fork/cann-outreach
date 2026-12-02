#pragma once
#include "kernel_tiling/kernel_tiling.h"

// Tiling 结构体：host 与 kernel 共享
BEGIN_TILING_DATA_DEF(ReluCustomTilingData)
  TILING_DATA_FIELD(uint32_t, total);       // 4 维 shape 的元素总数 N4*N3*N2*N1
  TILING_DATA_FIELD(uint32_t, tileLength);  // 每次搬入 UB 处理的元素个数
  TILING_DATA_FIELD(uint32_t, tileNum);     // 循环次数
END_TILING_DATA_DEF;
