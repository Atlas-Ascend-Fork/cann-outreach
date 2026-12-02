#pragma once
#include "kernel_tiling/kernel_tiling.h"

// Host 侧与 Kernel 侧共用的 tiling 数据结构
BEGIN_TILING_DATA_DEF(ReluTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 输入元素总数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData)
