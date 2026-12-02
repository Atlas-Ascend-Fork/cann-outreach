/**
 * \file gcd123_tiling.h
 * \brief Gcd123 算子 Tiling 数据结构定义（Host 侧 TilingFunc 填充，Kernel 侧消费）
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, outLen);    // 输出元素总数
    TILING_DATA_FIELD_DEF(uint32_t, selfLen);   // self 元素总数
    TILING_DATA_FIELD_DEF(uint32_t, otherLen);  // other 元素总数
    TILING_DATA_FIELD_DEF(uint32_t, n1);        // 输出 shape 最内维 (N1)
    TILING_DATA_FIELD_DEF(uint32_t, n2);        // 输出 shape (N2)
    TILING_DATA_FIELD_DEF(uint32_t, n3);        // 输出 shape (N3)
    TILING_DATA_FIELD_DEF(uint32_t, n4);        // 输出 shape 最外维 (N4)
    TILING_DATA_FIELD_DEF(uint32_t, sStride0);  // self 广播步长 dim0
    TILING_DATA_FIELD_DEF(uint32_t, sStride1);  // self 广播步长 dim1
    TILING_DATA_FIELD_DEF(uint32_t, sStride2);  // self 广播步长 dim2
    TILING_DATA_FIELD_DEF(uint32_t, sStride3);  // self 广播步长 dim3（1: 连续, 0: 最内维广播）
    TILING_DATA_FIELD_DEF(uint32_t, oStride0);  // other 广播步长 dim0
    TILING_DATA_FIELD_DEF(uint32_t, oStride1);  // other 广播步长 dim1
    TILING_DATA_FIELD_DEF(uint32_t, oStride2);  // other 广播步长 dim2
    TILING_DATA_FIELD_DEF(uint32_t, oStride3);  // other 广播步长 dim3（1: 连续, 0: 最内维广播）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

} // namespace optiling

#endif // GCD123_TILING_H
