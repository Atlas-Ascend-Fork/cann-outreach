#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
// tiling 结构体：Host 侧计算并下发，Kernel 侧通过 GET_TILING_DATA 解析
BEGIN_TILING_DATA_DEF(AtanhTilingData)
  TILING_DATA_FIELD(uint32_t, totalLength, 0)      // 4 维 shape 的元素总数 N4*N3*N2*N1
  TILING_DATA_FIELD(uint32_t, blockDim, 0)         // 使用的 AI Core 数量
  TILING_DATA_FIELD(uint32_t, blockLength, 0)      // 每个 Core 处理的元素数
  TILING_DATA_FIELD(uint32_t, tileNum, 0)          // 每个 Core 内部的分片次数
  TILING_DATA_FIELD(uint32_t, tileLength, 0)       // 每个分片的元素数
  TILING_DATA_FIELD(uint32_t, lastTileLength, 0)   // 最后一个分片的实际元素数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AtanhTilingData, AtanhTilingData)
}  // namespace optiling
