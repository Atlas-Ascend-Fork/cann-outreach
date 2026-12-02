/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共同引用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子 Tiling 数据
 *
 * Host 侧在 Tiling 函数中计算并写入，Kernel 侧通过 GET_TILING_DATA 反序列化获取。
 */
struct AddCustomTilingData {
    uint32_t totalLength;  ///< 总计算数据量（x/y/z 张量的元素总数，即 N2 * N1）
    uint32_t tileNum;      ///< 单核数据分块数量（每个 AI Core 内部再划分的块数）
};

#endif  // ADD_CUSTOM_TILING_H
