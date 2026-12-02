#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// Tiling 数据结构：Host 侧填充、Kernel 侧消费
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength, 1);  // 张量元素总数 N2 * N1
    TILING_DATA_FIELD(uint32_t, tileNum, 1);      // 单核内循环次数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

#endif // ADD_CUSTOM_TILING_H
