#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

// Host 侧传给 Kernel 侧的 tiling 信息
namespace optiling {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, size);     // 张量元素总个数
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);  // 每个核内部分块次数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
