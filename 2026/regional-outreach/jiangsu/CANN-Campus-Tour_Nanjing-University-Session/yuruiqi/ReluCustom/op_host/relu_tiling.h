/*!
 * \file relu_tiling.h
 * \brief Relu 算子 Tiling 定义文件（Host 侧与 Kernel 侧共享）。
 *
 * 该结构体由 Host 侧 Tiling 函数填充，序列化后传给 Kernel 侧，用于指导
 * 多核数据切分与循环次数。Kernel 侧通过相对路径引用本头文件。
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include <cstdint>

struct ReluTilingData {
    uint32_t totalLength;  // 总计算数据量（输入 shape 各维乘积，天然支持 4D [N4,N3,N2,N1]）
    uint32_t tileNum;      // 每个核上总计算数据分块个数
};

#endif  // RELU_TILING_H
