/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共同引用）
 *
 * 算子定义: z = x + y（逐元素加法）
 *   - 输入: x, y —— 2 维张量 [N2, N1], dtype=float16, format=ND
 *   - 输出: z    —— 2 维张量 [N2, N1], dtype=float16, format=ND
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子 Tiling 数据结构
 *
 * 逐元素加法不存在元素间依赖，Host 侧只需把总元素数传给 Kernel 侧，
 * 多核均分调度由 Kernel 通过 GetBlockIdx()/GetBlockNum() 完成。
 */
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算元素数（N2 * N1）
};

#endif  // ADD_CUSTOM_TILING_H
