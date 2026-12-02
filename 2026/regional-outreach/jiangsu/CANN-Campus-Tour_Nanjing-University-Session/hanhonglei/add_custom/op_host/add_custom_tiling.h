#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

struct AddCustomTilingData {
    uint32_t totalLength;  // 输入张量元素总数 (N1 * N2)
    uint32_t tileNum;      // 单核循环处理的数据块数
    uint32_t blockDims;    // 实际使用的核数
};

#endif  // ADD_CUSTOM_TILING_H
