/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 tiling 数据结构定义
 *
 * 该头文件由 Host 侧（tiling 实现）与 Kernel 侧（ascendc 计算核）共用，
 * 用于承载 Host 侧计算并下发到 Kernel 侧的切分信息。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom tiling 数据结构
 *
 * Host 侧根据输入张量形状计算得到，Kernel 侧据此领取各自负责的 tile 区间。
 */
struct AddCustomTiling {
    uint32_t coreNum;        ///< 参与计算的 AI Core 数量
    uint32_t totalElements;  ///< 张量总元素数（N2 * N1）
    uint32_t tileLen;        ///< 每个 tile 的元素个数
    uint32_t totalBlockNum;  ///< 切分得到的 tile 总数
};

#endif // ADD_CUSTOM_TILING_H
