/**
 * add_custom 算子 Tiling 数据结构定义
 *
 * 该结构体由 Host 侧（op_host/add_custom.cpp）在 TilingFunc 中填充，
 * 经框架序列化后传递给 Kernel 侧（op_kernel/add_custom.cpp）反序列化使用，
 * 因此 Host 与 Kernel 共用本头文件。
 *
 * 算子规格：
 *   - 功能：z = x + y（逐元素加法）
 *   - Shape：2 维 [N2, N1]
 *   - 数据类型：float16
 *   - 数据格式：ND（行优先）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;      // 数据总元素个数（N2 * N1）
    uint32_t blockNum;         // 参与并行计算的核（Block）数量，>= 1
    uint32_t numPerCore;       // 每个核处理的基础元素数 = totalLength / blockNum
    uint32_t tailNumLastCore;  // 最后一个核处理的元素数（含不能整除的余数），>= numPerCore
};

#endif  // ADD_CUSTOM_TILING_H
