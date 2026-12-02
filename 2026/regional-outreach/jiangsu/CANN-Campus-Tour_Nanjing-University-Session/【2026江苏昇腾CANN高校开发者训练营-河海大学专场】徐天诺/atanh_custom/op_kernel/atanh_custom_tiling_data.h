/**
 * @file    atanh_custom_tiling_data.h
 * @brief   atanh_custom 算子 Tiling 数据结构（host 与 kernel 共用）
 *
 * host 侧 tiling API 负责填充该结构，kernel 侧通过 GetTilingParam() 读取。
 * 4 维 [N4, N3, N2, N1] 逐元素运算只需元素总数，故仅保存 size = N4*N3*N2*N1。
 */
#ifndef ATANH_CUSTOM_TILING_DATA_H
#define ATANH_CUSTOM_TILING_DATA_H

#include <cstdint>

typedef struct {
    uint32_t size;  // 元素总数 = N4 * N3 * N2 * N1
} AtanhCustomTilingData;

#endif  // ATANH_CUSTOM_TILING_DATA_H
