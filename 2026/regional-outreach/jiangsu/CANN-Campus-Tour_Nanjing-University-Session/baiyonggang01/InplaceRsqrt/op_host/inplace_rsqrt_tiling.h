#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// InplaceRsqrt 算子 tiling 结构体
// 采用 每个核处理 blockLength 个元素、内部按 tileLength 分块双缓冲的切分方式
BEGIN_TILING_DATA_DEF(InplaceRsqrtTilingData)
    TILING_DATA_FIELD(uint32_t, totalNum);       // 输入张量元素总数
    TILING_DATA_FIELD(uint32_t, blockLength);    // 每个核处理的元素个数
    TILING_DATA_FIELD(uint32_t, tileNum);        // 每个核内部的分块数
    TILING_DATA_FIELD(uint32_t, tileLength);     // 每个分块的元素个数
    TILING_DATA_FIELD(uint32_t, lastTileLength); // 最后一个分块的元素个数
END_TILING_DATA_DEF

#endif // INPLACE_RSQRT_TILING_H
