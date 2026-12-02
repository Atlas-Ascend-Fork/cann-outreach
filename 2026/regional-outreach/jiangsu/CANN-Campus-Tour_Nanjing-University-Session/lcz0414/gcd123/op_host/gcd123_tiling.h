/**
 * @file gcd123_tiling.h
 *
 * Gcd123 算子 TilingData 定义（Host 侧与 Kernel 侧共用）。
 *
 * 约定：
 *   - Host 侧 TilingFunc 写入三个 4D shape 与广播后的总元素数；
 *   - Kernel 侧通过 GET_TILING_DATA 读回，用于 broadcast 索引映射与多核切分。
 *   - 所有 shape 均为 4 维 [N4, N3, N2, N1]（ND、行主序）；
 *   - selfShape / otherShape 必须满足标准 broadcast 关系；
 *   - outShape 为两者 broadcast 的结果。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD_DEF(uint64_t, totalLength);  // 广播后总元素数（= out 元素数）
    // self shape [N4, N3, N2, N1]
    TILING_DATA_FIELD_DEF(uint32_t, selfN4);
    TILING_DATA_FIELD_DEF(uint32_t, selfN3);
    TILING_DATA_FIELD_DEF(uint32_t, selfN2);
    TILING_DATA_FIELD_DEF(uint32_t, selfN1);
    // other shape [N4, N3, N2, N1]
    TILING_DATA_FIELD_DEF(uint32_t, otherN4);
    TILING_DATA_FIELD_DEF(uint32_t, otherN3);
    TILING_DATA_FIELD_DEF(uint32_t, otherN2);
    TILING_DATA_FIELD_DEF(uint32_t, otherN1);
    // out shape（broadcast 结果）[N4, N3, N2, N1]
    TILING_DATA_FIELD_DEF(uint32_t, outN4);
    TILING_DATA_FIELD_DEF(uint32_t, outN3);
    TILING_DATA_FIELD_DEF(uint32_t, outN2);
    TILING_DATA_FIELD_DEF(uint32_t, outN1);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

}  // namespace optiling

#endif  // GCD123_TILING_H
