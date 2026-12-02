/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 tiling 数据结构定义，Host 侧与 Kernel 侧共用。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tiling_data_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 张量元素总数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
