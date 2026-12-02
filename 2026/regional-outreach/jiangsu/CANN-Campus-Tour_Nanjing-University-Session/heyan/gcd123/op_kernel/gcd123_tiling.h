#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

// gcd123 Tiling 数据：Host 侧 Tiling 函数与 Kernel 侧共享
struct Gcd123TilingData {
    int64_t selfShape[4];   // self 输入 shape（4维）
    int64_t otherShape[4];  // other 输入 shape（4维）
    int64_t outShape[4];    // 输出 shape（self/other broadcast 结果）
    int64_t outSize;        // 输出元素总数
    int64_t coreSize;       // 每个 AI Core 处理的输出元素数（最后一个核可能更小）
};

#endif  // GCD123_TILING_H
