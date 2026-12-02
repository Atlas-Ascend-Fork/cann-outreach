/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义（Host 与 Kernel 共享）
 *
 * 本文件定义从 Host 侧 Tiling 函数传递到 Kernel 侧实现的 Tiling 数据结构。
 * op_host（Host 侧）与 op_kernel（Kernel 侧）共同包含本头文件，以保证两侧
 * 使用完全一致的内存布局。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @struct AddCustomTilingData
 * @brief add_custom 算子（z = x + y）的 Tiling 参数。
 *
 * 算子对形状为 [N2, N1]、数据类型为 float16（ND 格式）的二维张量执行逐元素
 * 加法。整个张量被视为一个连续的、共 totalLength 个元素的一维缓冲区，随后
 * 在 Kernel 侧按启动的 AI Core 数量进行切分，并在每个核上以固定 tile 处理。
 */
struct AddCustomTilingData {
    uint32_t totalLength;  // 需要计算的元素总数（N2 * N1）
};

#endif  // ADD_CUSTOM_TILING_H
