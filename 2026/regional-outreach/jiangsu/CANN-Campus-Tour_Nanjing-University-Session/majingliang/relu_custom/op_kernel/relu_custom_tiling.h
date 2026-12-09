#ifndef RELU_CUSTOM_TILING_H
#define RELU_CUSTOM_TILING_H
#include <cstdint>

// Kernel侧Tiling结构体：由Host侧Tiling函数填充
// 4维shape [N4, N3, N2, N1]的逐元素计算，kernel只需要总元素个数
struct ReluCustomTilingData {
    uint32_t totalLength;  // 张量元素总个数 N4*N3*N2*N1
    uint32_t tileNum;      // 每个核内切分的tile数
};
#endif // RELU_CUSTOM_TILING_H
