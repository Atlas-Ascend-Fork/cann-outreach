#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

namespace optiling {
// Tiling 数据结构，Host 侧填充，Kernel 侧通过 GetRawTilingData 读取
struct Gcd123TilingData {
    uint32_t totalNum = 0;      // 输出元素总数（broadcast 后）
    uint32_t selfShape[4];      // self 的 4 维 shape
    uint32_t otherShape[4];     // other 的 4 维 shape
    uint32_t outShape[4];       // 输出 4 维 shape
    uint32_t blockDim = 0;      // 实际使用的核数
};
} // namespace optiling

#endif // GCD123_TILING_H
