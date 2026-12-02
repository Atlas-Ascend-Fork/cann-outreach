/**
 * @file gcd123_tiling.h
 * @brief Gcd123 算子 Host/Kernel 共享的 Tiling 数据结构定义
 *
 * 该结构由 Host 侧 TilingFunc 填充并通过 RawTilingData 下发，
 * Kernel 侧通过 GET_TILING_DATA 宏解析，两端必须保持一致。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

struct Gcd123TilingData {
    uint64_t totalNum;      // broadcast 后输出元素总数
    uint64_t outShape[4];   // 输出形状 [N4, N3, N2, N1]（行主序，N1 为最低维）
    uint64_t selfShape[4];  // 输入 self 的 4 维形状
    uint64_t otherShape[4]; // 输入 other 的 4 维形状
    uint32_t blockDims;     // 参与计算的 AI Core（AIV）数量
};

#endif // GCD123_TILING_H
