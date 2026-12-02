/**
 * gcd123_tiling.h
 * Gcd123 算子的 Tiling 数据结构定义。
 * Host 侧（op_host/gcd123_tiling.cpp）负责填充，Kernel 侧通过
 * GET_TILING_DATA 读取。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "kernel_tiling/kernel_tiling.h"
#include <cstdint>

namespace optiling {

// 算子固定为 4 维 Shape：[N4, N3, N2, N1]
constexpr uint32_t GCD123_DIM_NUM = 4;

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
  // Broadcast 之后输出形状的元素总数（即 out 的元素个数）
  TILING_DATA_FIELD_DEF(uint32_t, totalLength)
  // Broadcast 后的输出 Shape：outShape[0..3] 对应 [N4, N3, N2, N1]
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, outShape)
  // self 在 Broadcast 展开后的步幅：第 d 维若为广播维（原 Shape 为 1）则步幅为 0，
  // 否则为该维右乘维度的连乘积
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, selfStride)
  // other 在 Broadcast 展开后的步幅，含义同上
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, otherStride)
TILING_DATA_END_DEF(Gcd123TilingData)

} // namespace optiling

#endif // GCD123_TILING_H
