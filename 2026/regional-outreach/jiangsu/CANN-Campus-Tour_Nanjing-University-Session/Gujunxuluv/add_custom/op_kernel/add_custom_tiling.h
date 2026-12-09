/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 TilingData 定义（标准 C++ 结构体）
 *
 * 该结构体定义在 op_kernel 目录下，由 Host 侧 TilingFunc 填充，
 * Kernel 侧通过 REGISTER_TILING_DEFAULT + GET_TILING_DATA 解析使用。
 * 约束：成员变量不支持指针、引用类型，不支持模板类/动态调度。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// add_custom 算子切分参数
struct AddCustomTilingData {
    uint32_t totalLength;  // 输入张量总元素个数（z = x + y，按元素总数切分）
    uint32_t tileNum;      // 每个核上数据再划分的 tile 个数（由 Host 侧根据数据量动态计算）
};

#endif  // ADD_CUSTOM_TILING_H
