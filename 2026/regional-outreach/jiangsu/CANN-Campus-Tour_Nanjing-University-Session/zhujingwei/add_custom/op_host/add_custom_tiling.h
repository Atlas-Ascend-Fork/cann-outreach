/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 tiling 数据结构定义（op_host）
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子 tiling 数据结构
 *
 * host（tiling 函数）与 device（核函数）共用，必须为 POD 类型。
 */
struct AddCustomTiling {
    uint64_t totalLen;     ///< 输入张量总元素数（shape[0] * shape[1]）
    uint64_t blockSize;    ///< 每块处理的元素数（half 单位）
    uint64_t totalBlocks;  ///< 总块数（向上取整）
    uint64_t coreCount;    ///< 参与计算的 AICore 数量
};

#endif  // ADD_CUSTOM_TILING_H
