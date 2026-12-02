/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义（Host / Kernel 两侧共用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子 Tiling 数据
 *
 * Host 侧 TilingFunc 填写，Kernel 侧读取，
 * 用于确定每个 Block（AI Core）的数据切分方式。
 */
struct AddCustomTilingData {
    uint32_t totalLength{0}; // 本次计算的总元素数（输入 x 的总长度）
    uint32_t tileNum{0};     // 每个 Block 内总分块数量
};

#endif // ADD_CUSTOM_TILING_H
