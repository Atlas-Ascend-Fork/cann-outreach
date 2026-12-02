#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// host 与 kernel 共享的 Tiling 结构
// 注意：字段顺序与类型必须与 host 侧填充保持完全一致
struct TilingDataInplaceRsqrt {
    uint32_t totalLength;    // 张量元素总数 N4*N3*N2*N1
    uint32_t blockLength;    // 每个核处理的元素数（向上对齐到 16）
    uint32_t tileLength;     // 核内每次搬运/计算的元素数（32B 对齐）
    uint32_t tileNum;        // 核内分块数
};

#endif  // INPLACE_RSQRT_TILING_H
