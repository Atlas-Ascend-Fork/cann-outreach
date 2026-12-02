/**
 * tiling 数据结构定义（host 与 kernel 共用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "kernel_tiling/kernel_tiling.h"

BEGIN_TILING_DATA_DEF(TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 张量元素总个数 (N1 * N2)
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个核循环搬运次数
END_TILING_DATA_DEF

#endif  // ADD_CUSTOM_TILING_H
