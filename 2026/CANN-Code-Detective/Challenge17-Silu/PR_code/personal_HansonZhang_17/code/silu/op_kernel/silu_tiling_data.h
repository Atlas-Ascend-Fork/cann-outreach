/*!
 * \file silu_tiling_data.h
 * \brief Silu 算子 tiling data 结构体
 *
 * 第 17 期（Challenge17-Silu）：单输入、无属性，`y[i] = x[i] * sigmoid(x[i])`。
 * ⇒ tiling 结构与第 15/16 期官方模板同构（只有 3 个 int64 计数字段），
 *   **不要**从 LeakyReLU（第 13 期）继承 `negativeSlope` 字段 —— 本题没有属性。
 *
 * ★ 三个字段名（totalNum / blockFactor / ubFactor）不能改：
 *   官方只读 kernel UT 会直接按字段名赋值
 *       tilingData->totalNum    = size;
 *       tilingData->blockFactor = size;
 *       tilingData->ubFactor    = size;
 *   字段名对不上 ⇒ 官方 UT 编译不过。
 */

#ifndef _SILU_TILING_DATA_H_
#define _SILU_TILING_DATA_H_

#include <cstdint>

struct SiluTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量（已按 32B 对齐）
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量（已按 32B 对齐）
};

#endif
