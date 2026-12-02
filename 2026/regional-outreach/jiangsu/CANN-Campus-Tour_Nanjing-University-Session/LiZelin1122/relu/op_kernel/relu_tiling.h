/**
 * @file relu_tiling.h
 * @brief Relu算子 Host侧与核函数（Kernel）侧共享的Tiling数据结构。
 *
 * 使用约束（AscendC TilingData规范）：
 *  - 使用标准C++语法定义纯数据结构，不定义成员函数、虚函数；
 *  - 字段不使用指针和引用；
 *  - 字段类型保持简单（定长、可直接复制）；
 *  - Kernel侧会读取的字段必须在Host侧Tiling函数中显式赋值。
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include <cstdint>

struct ReluTilingData {
    int64_t totalLength;  // 输入张量总元素个数
    uint32_t tileLength;  // 单块（tile）处理元素个数，要求 > 0 且 <= Kernel侧 MAX_TILE_LENGTH
};

#endif  // RELU_TILING_H
