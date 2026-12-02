#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TAtanhTilingData)
TILING_DATA_FIELD(uint32_t, totalNum) // 元素总数 N4*N3*N2*N1
TILING_DATA_FIELD(uint32_t, tileNum)  // 每个核处理的块数
TILING_DATA_FIELD(uint32_t, tailNum)  // 尾块元素数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Atanh, TAtanhTilingData)
} // namespace optiling

#endif // ATANH_TILING_H
