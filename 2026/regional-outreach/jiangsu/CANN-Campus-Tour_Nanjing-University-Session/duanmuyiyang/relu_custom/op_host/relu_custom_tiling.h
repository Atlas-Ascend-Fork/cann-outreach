#ifndef RELU_CUSTOM_TILING_H
#define RELU_CUSTOM_TILING_H

// Tiling 数据结构：host 侧填充，kernel 侧通过 GET_TILING_DATA 解析
struct ReluCustomTilingData {
    uint32_t totalLength;  // 输入元素总数 = N4*N3*N2*N1
    uint32_t tileLength;   // 每次搬入 UB 的元素个数
};

#endif  // RELU_CUSTOM_TILING_H
