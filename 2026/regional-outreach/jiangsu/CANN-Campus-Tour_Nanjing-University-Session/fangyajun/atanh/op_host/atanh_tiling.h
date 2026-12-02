#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// Tiling 数据结构，Host 侧填充，Kernel 侧解析
struct AtanhTilingData {
    uint32_t totalLength; // 输入元素总数
    uint32_t tileNum;     // 每个核内循环处理的分片数

    BEGIN_TILING_DATA_DEF(AtanhTilingData)
        TILING_DATA_FIELD_DEF(uint32_t, totalLength)
        TILING_DATA_FIELD_DEF(uint32_t, tileNum)
    END_TILING_DATA_DEF;

    BEGIN_TILING_DATA_DEF_PTR(AtanhTilingData)
        TILING_DATA_FIELD_DEF_PTR(uint32_t, totalLength)
        TILING_DATA_FIELD_DEF_PTR(uint32_t, tileNum)
    END_TILING_DATA_DEF_PTR;
};

#endif // ATANH_TILING_H
