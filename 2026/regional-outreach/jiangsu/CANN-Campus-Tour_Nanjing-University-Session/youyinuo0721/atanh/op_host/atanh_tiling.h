#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AtanhTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);    // 输入张量元素总数
  TILING_DATA_FIELD_DEF(uint32_t, perCoreNum);     // 每个核处理的元素数
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);        // 每个核内循环次数
  TILING_DATA_FIELD_DEF(uint32_t, tileLength);     // 单次搬运/计算的元素数
  TILING_DATA_FIELD_DEF(uint32_t, lastTileLength); // 最后一次循环处理的元素数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)

} // namespace optiling

#endif // ATANH_TILING_H
