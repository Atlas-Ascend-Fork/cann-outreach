#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * \file add_custom_tiling.h
 * \brief AddCustom 算子 Tiling 数据结构（Host 侧与 Kernel 侧共享）
 *
 * 切分方案：
 *   - 输出 z 为 [H, W]（H = max(Hx, Hy)，W = max(Wx, Wy)）
 *   - 二维切分：行 × 列块，每个列块固定 BLOCK_DIM 个 fp16 元素（2KB）
 *   - 总 tile 数 = H * ceil(W / BLOCK_DIM)，tile 编号 t = row * colBlocks + colIdx
 *   - 核函数中第 b 号 block 处理 t = b, b + blockNum, b + 2*blockNum, ...
 *
 * 注意：static constexpr 成员不占据结构体空间，不影响序列化布局。
 */
struct AddCustomTilingData {
    // ---- 编译期常量（不占序列化空间）----
    static constexpr uint32_t BLOCK_DIM = 1024;  // 每个列块的 fp16 元素个数（1024 * 2B = 2KB）
    static constexpr uint32_t CHUNK_ELEMS = 16;  // 32B 对齐搬运粒度 = 16 个 fp16 元素

    // ---- 运行时切分参数 ----
    uint32_t xShape0;        // x 的 shape：[xShape0, xShape1]
    uint32_t xShape1;
    uint32_t yShape0;        // y 的 shape：[yShape0, yShape1]
    uint32_t yShape1;
    uint32_t zShape0;        // 输出 shape：[zShape0, zShape1] = broadcast(x, y)
    uint32_t zShape1;
    uint32_t colBlocks;      // 每行列块数 = ceil(zShape1 / BLOCK_DIM)
    uint32_t lastColCount;   // 最后一个列块的元素个数（zShape1 % 16 == 0 保证其为 16 的倍数）
    uint32_t tileNum;        // 总 tile 数 = zShape0 * colBlocks
};

#endif // ADD_CUSTOM_TILING_H
