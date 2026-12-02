#pragma once

// 算子 tiling 数据结构定义
// host 侧填充，kernel 侧通过 GET_TILING_DATA 解析
#include "kernel_tiling/kernel_tiling.h"

BEGIN_TILING_DATA_DEF(AtanhTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);    // 输入张量总元素个数
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);        // 每个 AI Core 内部循环搬运/计算的次数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)
