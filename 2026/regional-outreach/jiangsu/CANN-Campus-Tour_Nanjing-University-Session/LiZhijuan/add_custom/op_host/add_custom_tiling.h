/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 TilingData 定义（Kernel 侧与 Host 侧共用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
// 张量总元素个数 = N2 * N1（2 维 [N2, N1]，ND 格式，内存连续）
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
END_TILING_DATA_DEF;
// 注册 TilingData 到 AddCustom 算子
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
