/**
 * @file add_custom_tiling.h
 *
 * add_custom 算子 Tiling 数据结构定义。
 * 该文件由 Host 侧与 Kernel 侧共同引用：
 *   - Host 侧在 TilingFunc 中将调度信息写入 TilingData；
 *   - Kernel 侧通过 GET_TILING_DATA 宏反序列化为该结构体实例。
 *
 * 注意: 本文件仅使用标准 C++ 类型，禁止包含 CANN 头文件，
 *       以保证在 Host（g++）与 Kernel（shrc）两侧均可编译。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子 Tiling 数据结构
 */
struct AddCustomTilingData {
    uint32_t totalLength;  ///< 输入张量 x 的总数据量（元素个数，= N2 * N1）
};

#endif  // ADD_CUSTOM_TILING_H
