#ifndef ATANH_TILING_H
#define ATANH_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_CLASS(AtanhTilingData)
TILING_DATA_FIELD(uint32_t, totalLength);  // 总元素个数 = N4*N3*N2*N1
TILING_DATA_FIELD(uint32_t, tileLength);   // 每次处理的元素个数
END_TILING_DATA_CLASS()
}
#endif
