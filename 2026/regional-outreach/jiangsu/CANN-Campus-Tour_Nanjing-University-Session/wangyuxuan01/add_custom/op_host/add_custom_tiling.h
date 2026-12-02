#pragma once
#include "kernel_tiling/kernel_tiling.h"

// add_custom 算子 tiling 数据结构
// 该结构同时被 Host 侧 (op_host) 与 Kernel 侧 (op_kernel) 使用，
// Host 侧填写后通过 tiling 参数传递给 Kernel。
namespace optiling {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength);  // 张量元素总数
    TILING_DATA_FIELD(uint32_t, tileNum);      // 每个 AI Core 内部循环次数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
}
