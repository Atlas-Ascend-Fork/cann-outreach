/**
 * add_custom 算子 Tiling 数据结构定义
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// 算子常量定义
constexpr uint32_t ADD_CUSTOM_TILE_LENGTH = 1024;   // 每个 tile 处理 1024 个元素
constexpr uint32_t ADD_CUSTOM_MAX_TILE_NUM = 65535; // 最大 tile 数量

// Tiling 数据结构
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    // 总元素数 N2 * N1
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    
    // tile 数量
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
    
    // 列数 N1
    TILING_DATA_FIELD_DEF(uint32_t, n1);
    
    // 行数 N2
    TILING_DATA_FIELD_DEF(uint32_t, n2);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(add_custom, AddCustomTilingData)

}  // namespace optiling

#endif // ADD_CUSTOM_TILING_H