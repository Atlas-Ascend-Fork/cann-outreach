#ifndef ATANH_CUSTOM_TILING_H
#define ATANH_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength)  // 4 维张量总元素数 N4*N3*N2*N1
    TILING_DATA_FIELD_DEF(uint32_t, perCoreNum)   // 每核处理元素数（向上取整）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AtanhCustom, TilingData)

}  // namespace optiling

#endif  // ATANH_CUSTOM_TILING_H
