#ifndef ATANH_CUSTOM_TILING_H
#define ATANH_CUSTOM_TILING_H

#include "register/tiling_data_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 张量元素总数 N4*N3*N2*N1
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AtanhCustom, TilingData)
} // namespace optiling

#endif // ATANH_CUSTOM_TILING_H
