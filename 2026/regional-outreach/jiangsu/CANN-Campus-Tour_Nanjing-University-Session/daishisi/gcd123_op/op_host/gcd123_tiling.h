#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

// tiling 数据结构：Host 侧填充，Kernel 侧通过 GET_TILING_DATA 解析
// Shape 固定 4 维 [N4, N3, N2, N1]，N1 为最内维
BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD(uint32_t, totalLen);        // 输出元素总数 = N4*N3*N2*N1（广播后）
    TILING_DATA_FIELD(uint32_t, selfShape[4]);    // self 的 shape
    TILING_DATA_FIELD(uint32_t, otherShape[4]);   // other 的 shape
    TILING_DATA_FIELD(uint32_t, selfStride[4]);   // self 在广播下的访问步长（广播维为 0）
    TILING_DATA_FIELD(uint32_t, otherStride[4]);  // other 在广播下的访问步长（广播维为 0）
    TILING_DATA_FIELD_ARR(uint32_t, outShape, 4); // 广播后的输出 shape
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

#endif // GCD123_TILING_H
