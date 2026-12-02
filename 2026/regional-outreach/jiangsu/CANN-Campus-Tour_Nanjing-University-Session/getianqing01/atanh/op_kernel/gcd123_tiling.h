#ifndef GCD123_TILING_H
#define GCD123_TILING_H
#include <cstdint>

// 算子固定按 4 维 Shape [N4, N3, N2, N1] 处理，不足 4 维时高位补 1
constexpr uint32_t GCD123_SHAPE_DIM_NUM = 4;

// Host 侧 Tiling 与核函数共享的调度数据结构
struct Gcd123TilingData {
    uint64_t totalLength;                                  // Broadcast 后输出张量元素总数
    uint32_t selfDims[GCD123_SHAPE_DIM_NUM];               // self 各维大小（高位补 1）
    uint32_t otherDims[GCD123_SHAPE_DIM_NUM];              // other 各维大小（高位补 1）
    uint64_t outStrides[GCD123_SHAPE_DIM_NUM];             // 输出行主序元素步长
    uint64_t selfStrides[GCD123_SHAPE_DIM_NUM];            // self 行主序元素步长
    uint64_t otherStrides[GCD123_SHAPE_DIM_NUM];           // other 行主序元素步长
};

#endif // GCD123_TILING_H
