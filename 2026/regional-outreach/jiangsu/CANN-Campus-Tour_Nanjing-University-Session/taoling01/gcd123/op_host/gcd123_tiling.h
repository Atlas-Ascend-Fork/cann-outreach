#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalNum);       // 输出元素总数
    TILING_DATA_FIELD_DEF(uint32_t, blockNum);       // 分块数（多核划分）
    TILING_DATA_FIELD_DEF(uint32_t, blockTail);      // 尾块元素数
    TILING_DATA_FIELD_DEF(uint64_t, selfShape[4]);   // self 各维（已广播对齐）
    TILING_DATA_FIELD_DEF(uint64_t, otherShape[4]);  // other 各维（已广播对齐）
    TILING_DATA_FIELD_DEF(uint64_t, outShape[4]);    // 输出各维
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)
}  // namespace optiling

#endif  // GCD123_TILING_H
