/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义
 *
 * 该结构体由 Host 侧（Tiling 计算）与 Kernel 侧（读取分区信息）共同引用，
 * 两侧必须保持定义一致。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// add_custom 算子的 Tiling 数据
struct AddCustomTilingData {
    uint32_t totalLength;        // 待计算元素总数（N2 * N1）
    uint32_t blockNum;           // 参与计算的 AI Core 数量
    uint32_t perBlock;           // 每个 AI Core 处理的基础元素数
    uint32_t perBlockRemainder;  // 前 perBlockRemainder 个 AI Core 各多处理 1 个元素
};

// 根据元素总数与 AI Core 数量填充 Tiling 数据（Host 侧调用）
void SetAddCustomTiling(AddCustomTilingData &tiling, uint32_t totalLength, uint32_t blockNum);

#endif // ADD_CUSTOM_TILING_H
