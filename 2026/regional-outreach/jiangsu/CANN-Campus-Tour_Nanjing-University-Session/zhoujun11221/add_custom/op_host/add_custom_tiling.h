#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "register/tilingdata_base.h"

// Tiling 数据结构：host 侧填充，device 侧通过 GET_TILING_DATA 读取
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 张量元素总数（N2 * N1）
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个 AI Core 内部循环分片数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
#endif // ADD_CUSTOM_TILING_H
