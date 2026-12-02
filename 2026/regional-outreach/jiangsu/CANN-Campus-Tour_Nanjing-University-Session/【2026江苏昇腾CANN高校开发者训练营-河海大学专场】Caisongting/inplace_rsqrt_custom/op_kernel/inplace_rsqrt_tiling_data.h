/**
 * @file    inplace_rsqrt_tiling_data.h
 * @brief   inplace_rsqrt 算子 Tiling 数据结构（host 与 kernel 共用）
 *
 * host 侧 tiling API 负责填充该结构，kernel 侧通过 GetTilingParam() 读取。
 * 原位运算只有一个张量，4 维 [N4, N3, N2, N1] 逐元素处理只需元素总数，
 * 故仅保存 size = N4*N3*N2*N1。
 */
#ifndef INPLACE_RSQRT_TILING_DATA_H
#define INPLACE_RSQRT_TILING_DATA_H

#include <cstdint>

typedef struct {
    uint32_t size;  // 元素总数 = N4 * N3 * N2 * N1
} InplaceRsqrtTilingData;

#endif  // INPLACE_RSQRT_TILING_DATA_H
