/**
 * add_custom 算子 Tiling 参数定义。
 * Host 侧计算 TilingData，Kernel 侧通过 GET_TILING_DATA 读取。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    // 输入/输出张量元素总数，二维展平后的长度 N2 * N1。
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    // 本次 Kernel 处理的 tile 数量。
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
    // 每个 tile 处理的最大元素数。
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);
    // 最后一个 tile 的实际元素数。
    TILING_DATA_FIELD_DEF(uint32_t, lastTileLength);
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H