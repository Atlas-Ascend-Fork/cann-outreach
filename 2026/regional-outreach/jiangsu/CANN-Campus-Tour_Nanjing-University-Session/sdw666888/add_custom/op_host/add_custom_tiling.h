/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子的 tiling 结构定义。
 *
 * TilingData 中存放 Kernel 侧需要的数据切分信息，
 * Host 侧计算后写入，Kernel 侧通过 GET_TILING_DATA 读取。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tiling_data_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TilingData)
    // 张量总元素个数 = N2 * N1
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    // 每个核循环处理的分片数
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
END_TILING_DATA_DEF()

REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
