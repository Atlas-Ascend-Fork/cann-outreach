/**
 * @file inplace_rsqrt_tiling.h
 * @brief InplaceRsqrt 算子 Tiling 数据结构定义（Host 与 Kernel 两侧共用）
 */
#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
BEGIN_TILING_DATA_DEF(InplaceRsqrtTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 张量元素总数 N4*N3*N2*N1
    TILING_DATA_FIELD_DEF(uint32_t, blockLength);  // 每个 AI Core 处理的元素数（ceil 分配）
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);   // 每个循环分片（tile）的元素数
END_TILING_DATA_DEF()
#pragma pack()

#endif // INPLACE_RSQRT_TILING_H
