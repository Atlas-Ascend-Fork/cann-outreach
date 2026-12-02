#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// Tiling 数据结构：Host 侧填充，Kernel 侧通过 GET_TILING_DATA 解析
BEGIN_TILING_DATA_DEF(ReluTilingData)
  TILING_DATA_FIELD(uint32_t, totalLength, 0);  // 输入元素总个数
  TILING_DATA_FIELD(uint32_t, tileLength, 0);   // 每次循环处理的元素个数
  TILING_DATA_FIELD(uint32_t, blockLength, 0);  // 每个 AI Core 处理的元素个数
  TILING_DATA_FIELD(uint32_t, tileNum, 0);      // 每个 AI Core 的循环次数
END_TILING_DATA_DEF

#endif  // RELU_TILING_H
