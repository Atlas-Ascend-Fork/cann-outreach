#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// AddCustom 算子的 Tiling 数据定义：
// Host 侧 TilingFunc 填充，Kernel 侧通过 GET_TILING_DATA 读取
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 张量元素总数，即 N2 * N1
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 每核内部分段数（不含双缓冲倍数）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
