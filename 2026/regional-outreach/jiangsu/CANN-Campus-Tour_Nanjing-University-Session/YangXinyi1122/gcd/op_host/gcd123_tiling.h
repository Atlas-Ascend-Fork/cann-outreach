/**
 * @file gcd123_tiling.h
 * @brief gcd123 算子 Host 侧 TilingData 定义（CANN 8.x TilingData 注册框架）
 *
 * 注意：BEGIN_TILING_DATA_DEF 中字段顺序必须与 Kernel 侧
 * op_kernel/gcd123_tiling.h 读取的 Gcd123TilingData POD（gcd123_math.h）
 * 严格一致（13 个 uint32_t 字段，顺序见 gcd123_math.h）。
 */
#ifndef GCD123_HOST_TILING_H
#define GCD123_HOST_TILING_H

#include "register/tilingdata_base.h"
#include "../gcd123_math.h"

namespace optiling
{
/* 声明 tiling 结构（字段顺序与 gcd123_math.h::Gcd123TilingData 一致） */
BEGIN_TILING_DATA_DEF(Gcd123TilingData)
TILING_DATA_FIELD_DEF(uint32_t, outSize); /* 输出总元素数 */
TILING_DATA_FIELD_DEF(uint32_t, outN1);
TILING_DATA_FIELD_DEF(uint32_t, outN2);
TILING_DATA_FIELD_DEF(uint32_t, outN3);
TILING_DATA_FIELD_DEF(uint32_t, outN4);
TILING_DATA_FIELD_DEF(uint32_t, selfN1);
TILING_DATA_FIELD_DEF(uint32_t, selfN2);
TILING_DATA_FIELD_DEF(uint32_t, selfN3);
TILING_DATA_FIELD_DEF(uint32_t, selfN4);
TILING_DATA_FIELD_DEF(uint32_t, otherN1);
TILING_DATA_FIELD_DEF(uint32_t, otherN2);
TILING_DATA_FIELD_DEF(uint32_t, otherN3);
TILING_DATA_FIELD_DEF(uint32_t, otherN4);
END_TILING_DATA_DEF;

/* 注册 tiling 结构到 gcd123 算子（第一个参数为算子类型名） */
REGISTER_TILING_DATA_CLASS(gcd123, Gcd123TilingData)

} /* namespace optiling */

#endif /* GCD123_HOST_TILING_H */
