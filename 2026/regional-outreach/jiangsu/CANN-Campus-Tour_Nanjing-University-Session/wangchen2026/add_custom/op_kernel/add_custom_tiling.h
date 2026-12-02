/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构（Host 侧与 Kernel 侧共享）。
 *
 * 多核切分约定：总数据量 N 平均分给 NUM_BLOCKS 个核，
 * 每个核的基础长度为 baseLength = N / NUM_BLOCKS，
 * 前 remainder = N % NUM_BLOCKS 个核各多取 1 个元素。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总数据量（元素个数，N2 * N1）
    uint32_t baseLength;   // 每个核的基础数据长度（元素个数）
    uint32_t remainder;    // 前 remainder 个核各多取 1 个元素
};
#endif // ADD_CUSTOM_TILING_H
