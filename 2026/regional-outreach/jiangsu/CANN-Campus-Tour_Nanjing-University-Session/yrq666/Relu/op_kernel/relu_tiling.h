/*!
 * \file relu_tiling.h
 * \brief Relu 算子 Host 侧与 Kernel 侧共享的 TilingData 结构体定义。
 *
 * 该结构体由 Host 侧 Tiling 函数填充，序列化后传给 Kernel 侧，用于指导
 * 多核数据切分与循环次数。Host 与 Kernel 共同引用此头文件，保证两侧字段一致。
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include <cstdint>

struct ReluTilingData {
    uint32_t totalLength;  // 需要计算的总元素个数（输入 shape 各维的乘积，天然支持 4D [N4,N3,N2,N1]）
    uint32_t tileNum;      // 每个核上总计算数据分块个数
};

#endif  // RELU_TILING_H
