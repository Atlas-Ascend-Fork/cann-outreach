/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 TilingData 结构定义
 *
 * 主机侧 TilingFunc 填充该结构后经 tiling buffer 下发给 kernel，
 * kernel 侧通过 GET_TILING_DATA 宏解析。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 张量元素总数 N2 * N1
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 每个核内循环搬运/计算的次数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
