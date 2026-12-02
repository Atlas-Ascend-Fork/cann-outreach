#ifndef ATANH_TILING_H_
#define ATANH_TILING_H_

/*
 * atanh 算子 Tiling 数据结构。
 * Host 侧填充后通过 GetRawTilingData 传递给 Kernel 侧。
 */
struct AtanhTilingData {
    uint32_t totalLength;  // 输入总元素个数
    uint32_t chunkLength;  // 每个核处理的元素个数（按 16 对齐）
    uint32_t tileLength;   // 核内每次循环处理的元素个数
    uint32_t tileNum;      // 每个核的循环次数
};

#endif  // ATANH_TILING_H_
