/**
 * @file    tiling.h
 * @brief   add_custom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共享）
 *
 * Tiling 参数由 Host 侧根据输入张量形状计算得到，序列化后传入 Kernel 侧，
 * 用于指导 Kernel 侧如何分块搬运与计算数据。
 */
#ifndef TILING_H
#define TILING_H

#include <cstdint>

// add_custom 算子 Tiling 参数结构体
// 使用 __align(32) 保证 32 字节对齐，满足搬运指令的对齐要求。
struct __align(32) AddTilingData {
    uint32_t totalSize;  ///< 张量总元素数（N2 * N1）
    uint32_t blockNum;   ///< 整块数量（每块 BLOCK_SIZE 个元素）
    uint32_t tailNum;    ///< 尾部元素数量（不足一整块的部分）
};

#endif  // TILING_H
