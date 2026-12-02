/**
 * @file    add_custom_tiling_data.h
 * @brief   add_custom 算子 Tiling 数据结构（host 与 kernel 共用）
 *
 * host 侧 tiling API 负责填充该结构，kernel 侧通过 GetTilingParam() 读取。
 * 2 维 [N2, N1] 逐元素加法只需元素总数，故仅保存 size = N2 * N1。
 */
#ifndef ADD_CUSTOM_TILING_DATA_H
#define ADD_CUSTOM_TILING_DATA_H

#include <cstdint>

typedef struct {
    uint32_t size;  // 元素总数 = N2 * N1
} AddCustomTilingData;

#endif  // ADD_CUSTOM_TILING_DATA_H
