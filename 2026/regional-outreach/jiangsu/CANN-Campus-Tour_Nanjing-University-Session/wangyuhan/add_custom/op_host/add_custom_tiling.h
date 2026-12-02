/**
 * add_custom 算子 Tiling 数据结构定义
 * Host 侧写入，Kernel 侧读取，两边共用同一份定义。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    // 总元素个数（二维 shape 展平后的长度）
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    // 每个 AI Core 负责的元素个数（已按 32B 对齐）
    TILING_DATA_FIELD_DEF(uint32_t, blockLength);
    // 单个 AI Core 内的搬运次数
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
    // 单次搬运的元素个数
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);
    // 最后一次搬运的元素个数（尾块）
    TILING_DATA_FIELD_DEF(uint32_t, lastTileLength);
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
