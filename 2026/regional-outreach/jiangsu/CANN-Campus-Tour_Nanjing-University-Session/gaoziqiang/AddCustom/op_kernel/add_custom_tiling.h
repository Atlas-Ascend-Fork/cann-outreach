#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// TilingData：Host 侧计算、通过 tiling 传给 Kernel 侧
// totalLength = N1 * N2（2维张量元素总数）
// tileNum     = 每个 AI Core 内部分块个数（再乘 BUFFER_NUM 份双缓冲）
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength)
    TILING_DATA_FIELD(uint32_t, tileNum)
END_TILING_DATA_DEF

#endif // ADD_CUSTOM_TILING_H
