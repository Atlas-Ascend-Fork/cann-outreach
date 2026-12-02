#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalNum);   // broadcast 后输出元素总数
    TILING_DATA_FIELD_DEF(uint32_t, selfNum);    // self 输入元素总数
    TILING_DATA_FIELD_DEF(uint32_t, otherNum);   // other 输入元素总数
    TILING_DATA_FIELD_DEF(uint32_t, dimNum);     // 维度数，固定为 4
    TILING_DATA_FIELD_DEF_ARRAY(uint32_t, outShape, 4);  // 输出 shape [N4, N3, N2, N1]
    TILING_DATA_FIELD_DEF_ARRAY(uint32_t, selfShape, 4);
    TILING_DATA_FIELD_DEF_ARRAY(uint32_t, otherShape, 4);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

}  // namespace optiling

#endif  // GCD123_TILING_H
