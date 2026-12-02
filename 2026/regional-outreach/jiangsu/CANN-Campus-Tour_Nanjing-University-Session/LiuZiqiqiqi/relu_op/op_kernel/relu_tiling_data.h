/*!
 * \file    relu_tiling_data.h
 * \brief   Relu 算子 Tiling 数据结构定义（host 侧与 kernel 侧共享）
 */
#pragma once

#include <cstdint>

/**
 * Relu 算子 Tiling 数据
 *
 * 由 host 侧 Tiling 函数计算后，经 GM 传递到 kernel 侧，
 * 用于指导多核切分与分块搬运。
 */
typedef struct {
    uint32_t totalLength;  ///< 输入张量元素总数（4D shape 各维乘积）
    uint32_t tileNum;      ///< 切分后的 tile 总数，每个 tile 为 TILE_LEN(2048) 个元素
} ReluTilingData;
