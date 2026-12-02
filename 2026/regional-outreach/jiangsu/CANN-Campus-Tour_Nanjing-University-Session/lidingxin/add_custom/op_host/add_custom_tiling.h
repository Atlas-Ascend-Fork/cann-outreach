// add_custom 算子 Tiling 数据结构定义
// 被 op_host 与 op_kernel 共同包含, 保证两侧布局一致

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength) // 总元素数 N2 * N1
    TILING_DATA_FIELD_DEF(uint32_t, tileNum)     // 每个 Core 内分片数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
