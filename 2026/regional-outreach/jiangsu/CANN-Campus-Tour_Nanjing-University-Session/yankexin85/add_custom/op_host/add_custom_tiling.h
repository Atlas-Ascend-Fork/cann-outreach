#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);   // 张量元素总数 N2*N1
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);       // 每核处理的分块数
    TILING_DATA_FIELD_DEF(uint32_t, blockLength);   // 每分块元素数
    TILING_DATA_FIELD_DEF(uint32_t, lastBlockLength); // 尾分块元素数
END_TILING_DATA_DEF(AddCustomTilingData, true)
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
