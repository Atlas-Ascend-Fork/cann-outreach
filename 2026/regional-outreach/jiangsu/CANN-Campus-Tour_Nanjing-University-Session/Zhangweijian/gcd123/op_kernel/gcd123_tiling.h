#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

// Host 侧与 Kernel 侧共享的 Tiling 数据结构
struct Gcd123TilingData {
    uint64_t totalOut;      // broadcast 后输出的总元素数
    uint32_t outShape[4];   // 输出 shape，形如 [N4, N3, N2, N1]
    uint32_t selfShape[4];  // self 的 shape
    uint32_t otherShape[4]; // other 的 shape
};

#endif // GCD123_TILING_H
