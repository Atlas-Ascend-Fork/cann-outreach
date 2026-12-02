#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// atanh 算子 TilingData 定义
// 输入输出均为 float16、ND 格式、4 维形状 [N4, N3, N2, N1]
BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength);    // 每个核需处理的总元素数
    TILING_DATA_FIELD(uint32_t, tileLength);     // 每次循环搬运并计算的元素数
    TILING_DATA_FIELD(uint32_t, lastTileLength); // 最后一次循环处理的元素数（尾块）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)

#endif // ATANH_TILING_H
