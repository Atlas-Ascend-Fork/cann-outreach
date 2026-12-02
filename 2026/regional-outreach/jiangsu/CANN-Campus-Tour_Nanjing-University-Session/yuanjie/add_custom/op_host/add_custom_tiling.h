/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共享）
 *
 * 该结构体在 Host 侧 Tiling 函数中填充，经 tiling 数据通道传入 Kernel 侧，
 * Kernel 侧通过 GetTiling() 读取。因此 Host 与 Kernel 必须使用完全一致的
 * 内存布局，请勿修改字段顺序或类型。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/// add_custom 算子 Tiling 数据
struct TilingData {
    uint64_t totalLen;   ///< 输入/输出张量总元素个数（N2 * N1）
    uint32_t perCoreLen; ///< 每个 AI Core 处理的数据长度（元素个数，向上取整）
    uint32_t coreNum;    ///< 参与计算的 AI Core 数量
    uint32_t reserved;   ///< 对齐保留字段，置 0
};

#endif  // ADD_CUSTOM_TILING_H
