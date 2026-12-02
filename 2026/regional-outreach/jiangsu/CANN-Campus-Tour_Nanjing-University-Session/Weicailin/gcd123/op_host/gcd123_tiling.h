/**
 * @file gcd123_tiling.h
 *
 * Gcd123 算子 TilingData 定义（host / kernel 两侧共用）。
 *
 * host 侧在 TilingFunc 中填充并通过 SaveToBuffer 序列化下发；
 * kernel 侧通过 GET_TILING_DATA 反序列化后直接读取字段。
 *
 * 三个 Shape 均为 4 维 [N4, N3, N2, N1]（ND 格式）：
 *   selfShape  与 otherShape 满足标准 broadcast 关系（同维相等或其一为 1）；
 *   outShape   为 selfShape 与 otherShape 的 broadcast 结果。
 * totalLength  为 outShape 的元素总数（kernel 按该值在 AI Core 间切分）。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
TILING_DATA_FIELD_DEF(uint64_t, totalLength);
TILING_DATA_FIELD_DEF(uint32_t, selfN4);
TILING_DATA_FIELD_DEF(uint32_t, selfN3);
TILING_DATA_FIELD_DEF(uint32_t, selfN2);
TILING_DATA_FIELD_DEF(uint32_t, selfN1);
TILING_DATA_FIELD_DEF(uint32_t, otherN4);
TILING_DATA_FIELD_DEF(uint32_t, otherN3);
TILING_DATA_FIELD_DEF(uint32_t, otherN2);
TILING_DATA_FIELD_DEF(uint32_t, otherN1);
TILING_DATA_FIELD_DEF(uint32_t, outN4);
TILING_DATA_FIELD_DEF(uint32_t, outN3);
TILING_DATA_FIELD_DEF(uint32_t, outN2);
TILING_DATA_FIELD_DEF(uint32_t, outN1);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

} // namespace optiling

#endif // GCD123_TILING_H
