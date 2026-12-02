#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

// add_custom 算子的 Tiling 数据结构（Host 侧定义，内核侧通过 GET_TILING_DATA 读取）
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 张量总元素个数
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 单核内部分块数
END_TILING_DATA_DEF;

// 注册 tiling 结构，供框架在序列化/反序列化时使用
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
