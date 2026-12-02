#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "kernel_tiling/kernel_tiling.h"

// Tiling 结构体：kernel 侧通过 GET_TILING_DATA 获取
struct AddCustomTilingData {
    uint32_t totalLength; // 张量总元素个数 = N1 * N2
};

#endif // ADD_CUSTOM_TILING_H
