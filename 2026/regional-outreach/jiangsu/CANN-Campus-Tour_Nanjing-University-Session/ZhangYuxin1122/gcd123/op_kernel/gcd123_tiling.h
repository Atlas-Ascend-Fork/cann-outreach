/**
 * Gcd123 算子 Tiling 数据结构（Host 侧与 Kernel 侧共享）
 *
 * Host 侧 TilingFunc 负责计算各字段并写入 TilingData；
 * Kernel 侧通过 GET_TILING_DATA 取出使用。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

// 本算子固定 4 维输入输出
static constexpr uint32_t GCD123_SHAPE_DIM = 4;

struct Gcd123TilingData {
    uint32_t totalNum;        // 输出元素总数（4 个输出维的乘积）
    uint32_t blockDim;        // 每个核处理的元素数（最后一个核处理余数）
    uint32_t coreNum;         // 实际参与计算的核数
    uint32_t selfShape[4];    // self 输入形状，顺序 [N4, N3, N2, N1]
    uint32_t otherShape[4];   // other 输入形状，顺序 [N4, N3, N2, N1]
    uint32_t outShape[4];     // 输出形状（= self 与 other 的 Broadcast），顺序 [N4, N3, N2, N1]
};

#endif // GCD123_TILING_H
