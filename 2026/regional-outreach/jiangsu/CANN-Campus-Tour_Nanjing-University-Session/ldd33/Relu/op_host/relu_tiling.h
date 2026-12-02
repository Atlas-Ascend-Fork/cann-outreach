/**
 * @file relu_tiling.h
 * @brief Relu算子Tiling数据结构，Host侧与Kernel侧共同引用
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include <cstdint>

// Relu算子Tiling数据：
// 由Host侧Tiling函数填充，Kernel入口通过REGISTER_TILING_DEFAULT/GET_TILING_DATA反序列化获取
struct ReluTilingData {
    uint32_t totalLength;  // 输入张量元素总数（4维shape [N4,N3,N2,N1] 各维之积）
    uint32_t tileNum;      // 每个核上的计算数据分块数
};

#endif  // RELU_TILING_H
