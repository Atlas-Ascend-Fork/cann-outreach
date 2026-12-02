/*
 * Gcd123 算子 Tiling 数据结构定义
 * Host 侧填充、Kernel 侧通过 GET_TILING_DATA 获取。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, selfShape0);
    TILING_DATA_FIELD_DEF(uint32_t, selfShape1);
    TILING_DATA_FIELD_DEF(uint32_t, selfShape2);
    TILING_DATA_FIELD_DEF(uint32_t, selfShape3);
    TILING_DATA_FIELD_DEF(uint32_t, otherShape0);
    TILING_DATA_FIELD_DEF(uint32_t, otherShape1);
    TILING_DATA_FIELD_DEF(uint32_t, otherShape2);
    TILING_DATA_FIELD_DEF(uint32_t, otherShape3);
    TILING_DATA_FIELD_DEF(uint32_t, outShape0);
    TILING_DATA_FIELD_DEF(uint32_t, outShape1);
    TILING_DATA_FIELD_DEF(uint32_t, outShape2);
    TILING_DATA_FIELD_DEF(uint32_t, outShape3);
    TILING_DATA_FIELD_DEF(uint32_t, selfTotal);
    TILING_DATA_FIELD_DEF(uint32_t, otherTotal);
    TILING_DATA_FIELD_DEF(uint32_t, outTotal);
END_TILING_DATA_DEF;

// 注册 tiling 数据到对应的算子
REGISTER_TILING_DATA_CLASS(Gcd123, TilingData)

} // namespace optiling

#endif // GCD123_TILING_H
