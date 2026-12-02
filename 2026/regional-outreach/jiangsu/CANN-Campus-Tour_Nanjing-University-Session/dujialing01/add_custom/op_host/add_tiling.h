#ifndef ADD_TILING_H
#define ADD_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// Host 与 Kernel 共享的 tiling 数据结构
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD(uint32_t, totalLength);  // 张量元素总个数 N2 * N1
  TILING_DATA_FIELD(uint32_t, tileLength);   // 每核每次搬运的元素个数（按 16 对齐）
END_TILING_DATA_DEF;

#endif // ADD_TILING_H
