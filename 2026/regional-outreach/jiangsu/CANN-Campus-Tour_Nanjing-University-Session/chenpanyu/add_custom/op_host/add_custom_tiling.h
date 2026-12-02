/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 Tiling 数据结构定义（Host / Kernel 共用）
 *
 * 算子功能：z = x + y（逐元素加法）
 * 数据类型：float16；数据格式：ND；形状：2 维 [N2, N1]
 *
 * 说明：
 *   本头文件定义 Host 侧 Tiling 函数与 Kernel 侧入口函数之间共享的数据结构。
 *   Host 侧 Tiling 函数填充该结构并序列化到 GM；Kernel 侧通过 tiling 参数
 *   将其还原为指针读取。字段顺序和类型必须与 Host 侧注册结构严格一致。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子 Tiling 数据结构
 */
struct AddCustomTilingData
{
    uint64_t xSize{0};      ///< 输入张量 x 的元素个数（N2 * N1）
    uint64_t ySize{0};      ///< 输入张量 y 的元素个数（N2 * N1）
    uint64_t zSize{0};      ///< 输出张量 z 的元素个数（N2 * N1）
    uint64_t totalSize{0};  ///< 参与计算的总元素个数（等于 zSize）
    uint32_t coreCount{1};  ///< 参与本次算子计算的 AI Core 数量
};

#endif // ADD_CUSTOM_TILING_H
