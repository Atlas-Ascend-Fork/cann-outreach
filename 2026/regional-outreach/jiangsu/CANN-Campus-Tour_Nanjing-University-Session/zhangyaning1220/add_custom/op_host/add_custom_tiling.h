/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 TilingData 结构定义。
 *
 * 该结构在 Host 侧（add_custom_tiling.cpp）填充，
 * 通过 RAW TILING DATA 传递到 Kernel 侧（op_kernel/add_custom.cpp）。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD(uint32_t, totalLength);  // 张量元素总数（N1 * N2）
  TILING_DATA_FIELD(uint32_t, tileLength);   // 每次计算分片的长度
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
