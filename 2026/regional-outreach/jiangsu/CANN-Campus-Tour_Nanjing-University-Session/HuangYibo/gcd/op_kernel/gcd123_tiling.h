// Tiling结构体定义的头文件（Host 与 Kernel 共享）
#pragma once

#include <cstdint>

struct Gcd123TilingData {
    uint32_t totalLength;   // 输出总元素个数（Broadcast 后 shape 的元素数）
    uint32_t outShape[4];   // 输出 shape [N4, N3, N2, N1]
    uint32_t selfShape[4];  // 输入 self 的 shape
    uint32_t otherShape[4]; // 输入 other 的 shape
};
