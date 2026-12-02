#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// Tiling 数据结构定义：
// Host 侧 TilingFunc 填充，Kernel 侧通过 GET_TILING_DATA 读取。
namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD(uint32_t, totalLength);  // 张量元素总个数（N2 * N1）
    TILING_DATA_FIELD(uint32_t, tileNum);      // 单核内分块次数
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
