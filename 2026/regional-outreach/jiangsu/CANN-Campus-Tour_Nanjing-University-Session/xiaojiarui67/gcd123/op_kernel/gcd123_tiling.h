#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

// Gcd123 算子 Tiling 数据结构（Host 侧与 Kernel 侧共用）。
// 输入 self/other 为 4 维 [N4, N3, N2, N1]，二者满足 Broadcast 关系，
// 输出 out 的 shape 为二者 Broadcast 后的结果。
// stride 以元素个数为单位；若某维为 Broadcast 维，则该维 stride 为 0。
struct Gcd123TilingData {
    uint32_t outTotal;        // Broadcast 后输出元素总数
    uint32_t dimN4;           // 输出第 0 维大小
    uint32_t dimN3;           // 输出第 1 维大小
    uint32_t dimN2;           // 输出第 2 维大小
    uint32_t dimN1;           // 输出第 3 维大小（最内维）
    uint32_t selfStrideN4;    // self 第 0 维步长（元素数）
    uint32_t selfStrideN3;    // self 第 1 维步长
    uint32_t selfStrideN2;    // self 第 2 维步长
    uint32_t selfStrideN1;    // self 第 3 维步长
    uint32_t otherStrideN4;   // other 第 0 维步长
    uint32_t otherStrideN3;   // other 第 1 维步长
    uint32_t otherStrideN2;   // other 第 2 维步长
    uint32_t otherStrideN1;   // other 第 3 维步长
};

#endif // GCD123_TILING_H
