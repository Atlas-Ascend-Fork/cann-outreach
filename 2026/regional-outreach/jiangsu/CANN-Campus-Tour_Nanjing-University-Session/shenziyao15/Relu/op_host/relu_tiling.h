#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// Relu 算子 tiling 数据结构（Host 侧填充、Kernel 侧读取）
BEGIN_TILING_DATA_DEF(ReluTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 张量元素总数 N4*N3*N2*N1
    TILING_DATA_FIELD_DEF(uint32_t, blockLength);  // 每个核处理的最大元素数（向上取整）
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);   // 每次搬运/计算的 tile 元素数（32 的倍数）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData)

#endif  // RELU_TILING_H
