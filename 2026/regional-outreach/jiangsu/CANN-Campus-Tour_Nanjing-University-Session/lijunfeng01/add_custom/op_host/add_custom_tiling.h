/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 tiling 数据结构与 Kernel 函数声明（Host / Kernel 共用）
 *
 * z = x + y，x、y、z 均为 2 维 [N2, N1] float16 ND 张量。
 * 本示例采用单 AI Core 执行，tiling 只计算总元素数与当前 Core 的数据范围。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

namespace optiling {

/**
 * @brief 每次搬运到 UB 的元素个数（half）。
 * 32 个 half = 64 字节，满足 MTE2 搬运字节数为 32 字节整数倍的要求。
 */
constexpr uint32_t BLOCK_SIZE = 32;

/**
 * @brief add_custom 算子 tiling 数据
 */
struct TilingAddCustom {
    uint32_t blockDim;  ///< blockDim（单 Core 执行，仅为接口兼容）
    uint32_t coreNum;   ///< 使用的 AI Core 数量
    uint64_t totalSize; ///< 输入张量总元素数 = N2 * N1
    uint64_t curSize;   ///< 当前 Core 处理的元素数
    uint64_t curOffset; ///< 当前 Core 处理的元素起始偏移（元素单位）
};

/**
 * @brief 逐元素加法 Ascend C 实现（定义在 op_kernel/add_custom.cpp 中）
 *
 * @param xGm    输入 x 的 GM 地址
 * @param yGm    输入 y 的 GM 地址
 * @param zGm    输出 z 的 GM 地址
 * @param tiling tiling 数据
 */
void AddCustom(uint64_t xGm, uint64_t yGm, uint64_t zGm, TilingAddCustom *tiling);

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
