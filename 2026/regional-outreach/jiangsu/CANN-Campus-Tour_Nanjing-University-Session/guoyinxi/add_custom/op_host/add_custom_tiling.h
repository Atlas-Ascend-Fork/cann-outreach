#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD(uint32_t, totalLength)  // 张量元素总数
    TILING_DATA_FIELD(uint32_t, tileNum)      // 每个 AI Core 内部循环分片数
END_TILING_DATA_DEF(TilingData)

REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
