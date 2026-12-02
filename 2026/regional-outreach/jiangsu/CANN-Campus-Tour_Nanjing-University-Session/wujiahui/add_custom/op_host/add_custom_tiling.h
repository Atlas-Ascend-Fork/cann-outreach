#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// =============================================================================
// add_custom 算子 Tiling 数据结构
//   host 侧在 TilingFunc 中计算并写入，kernel 侧通过 GET_TILING_DATA 读取。
//
//   totalLength : 输入张量 x 的总元素数（2D [N2, N1] -> N2 * N1）。
//                 逐元素加法中 x / y / z 元素数相同，用 x 的元素数即可。
//
//   核数切分（blockDim）不放入本结构，而是通过 context->SetBlockDim(coreNum)
//   设置，kernel 侧用 GetBlockNum() / GetBlockIdx() 读取，见 add_custom.cpp。
// =============================================================================
BEGIN_TILING_DATA_DEF(TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 总元素数 N2 * N1
END_TILING_DATA_DEF;

// 将 TilingData 类注册到 AddCustom 算子
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
