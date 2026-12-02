/**
 * Gcd123 算子 tiling 数据结构（Host 侧）
 *
 * 说明：
 *  - 本文件与 op_kernel/gcd123/gcd123_tiling.h 必须保持字段完全一致
 *    （字段顺序、类型、数组长度），两侧内存布局以 Host 侧为准。
 *  - Shape 约定为固定 4 维 [N4, N3, N2, N1]，dim0 为最外层（行主序）。
 */
#ifndef GCD123_HOST_TILING_H
#define GCD123_HOST_TILING_H

#include <cstdint>

// Gcd123 固定 4 维 shape
#define GCD123_DIM 4

struct Gcd123TilingData {
    // 三个 shape（广播前 / 广播后）
    uint32_t outShape[GCD123_DIM];     // self 与 other 广播后的输出 shape
    uint32_t selfShape[GCD123_DIM];    // self 原始 shape
    uint32_t otherShape[GCD123_DIM];   // other 原始 shape

    // 总元素数
    uint32_t outTotal;
    uint32_t selfTotal;
    uint32_t otherTotal;

    // 各 tensor 的分维内步长：dimStride[d] = 维度 d 之后各维度之积
    // （用于 kernel 侧 out 线性索引 -> self/other 线性索引的广播映射）
    uint32_t outDimStride[GCD123_DIM];
    uint32_t selfDimStride[GCD123_DIM];
    uint32_t otherDimStride[GCD123_DIM];

    // 块切分参数（1D 切分，按 out 线性元素）
    uint32_t coreCount;    // AICore 数量
    uint32_t blockNum;     // 每个 AICore 需处理的块数
    uint32_t blockSize;    // 每块元素数
    uint32_t padCount;     // 尾块需补零的元素数
};

inline uint32_t GetGcd123TilingDataSize() {
    return static_cast<uint32_t>(sizeof(Gcd123TilingData));
}

#endif  // GCD123_HOST_TILING_H
