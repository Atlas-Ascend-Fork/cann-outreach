#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// Kernel 侧与 Host 侧共享的 Tiling 数据结构
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 张量元素总数
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个 AI Core 内部的分片数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

#endif  // ADD_CUSTOM_TILING_H
