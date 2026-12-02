/**
 * @file    gcd123_tiling_data.h
 * @brief   gcd123 算子 Tiling 数据结构（host 与 kernel 共用）
 *
 * host 侧 tiling API 负责填充该结构，kernel 侧通过 GetTilingParam() 读取。
 *
 * 由于 self 与 other 满足 broadcast 关系，kernel 需要知道输出 shape 以及
 * 各输入每一维的元素步长（stride，按元素个数计）：
 *   - 某维上输入 size 为 1 时，该维 stride 记 0，表示广播；
 *   - 其余维度 stride 为其后缀乘积（ND 连续内存行主序）。
 */
#ifndef GCD123_TILING_DATA_H
#define GCD123_TILING_DATA_H

#include <cstdint>

typedef struct {
    uint32_t outShape[4];      // 输出 shape [N4, N3, N2, N1]（broadcast 后）
    uint32_t selfStride[4];    // self 每维元素步长，广播维为 0
    uint32_t otherStride[4];   // other 每维元素步长，广播维为 0
} Gcd123TilingData;

#endif  // GCD123_TILING_DATA_H
