// Tiling 参数定义：Host 侧与 Kernel 侧共享
#ifndef ATANH_TILING_H
#define ATANH_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 总计算数据量（[N4,N3,N2,N1] 展平后）
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个核上总计算数据分块个数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Atanh, TilingData)
} // namespace optiling

#endif // ATANH_TILING_H
