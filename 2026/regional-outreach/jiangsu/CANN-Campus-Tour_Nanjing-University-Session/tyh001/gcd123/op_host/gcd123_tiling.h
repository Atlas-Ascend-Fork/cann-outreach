#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// 4 维 Shape [N4, N3, N2, N1] 的 tiling 数据结构
BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    // 输出元素总数
    TILING_DATA_FIELD(uint32_t, totalElements, 0);
    // self 的 4 维 Shape
    TILING_DATA_FIELD(uint32_t, selfShape0, 0);
    TILING_DATA_FIELD(uint32_t, selfShape1, 0);
    TILING_DATA_FIELD(uint32_t, selfShape2, 0);
    TILING_DATA_FIELD(uint32_t, selfShape3, 0);
    // other 的 4 维 Shape
    TILING_DATA_FIELD(uint32_t, otherShape0, 0);
    TILING_DATA_FIELD(uint32_t, otherShape1, 0);
    TILING_DATA_FIELD(uint32_t, otherShape2, 0);
    TILING_DATA_FIELD(uint32_t, otherShape3, 0);
    // 输出的 4 维 Shape（broadcast 之后）
    TILING_DATA_FIELD(uint32_t, outShape0, 0);
    TILING_DATA_FIELD(uint32_t, outShape1, 0);
    TILING_DATA_FIELD(uint32_t, outShape2, 0);
    TILING_DATA_FIELD(uint32_t, outShape3, 0);
    // 每个核一次内层循环处理的元素数
    TILING_DATA_FIELD(uint32_t, tileLength, 0);
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

} // namespace optiling

#endif // GCD123_TILING_H
