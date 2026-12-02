/**
 * @file  add_custom_tiling.h
 * @brief AddCustom 算子 TilingData 结构定义（host / kernel 共用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 总计算数据量（N2 * N1）
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 每个核上数据分块个数
END_TILING_DATA_DEF;

// 将 TilingData 结构注册到 AddCustom 算子
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
