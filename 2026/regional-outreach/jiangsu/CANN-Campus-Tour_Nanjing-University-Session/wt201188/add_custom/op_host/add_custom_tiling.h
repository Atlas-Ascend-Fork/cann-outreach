/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共享）
 *
 * Tiling 负责把 Host 侧计算出的调度信息（数据总量、分块数）传入核函数执行。
 * Kernel 侧通过相对路径引用本文件：#include "../op_host/add_custom_tiling.h"
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// AddCustom 算子 Tiling 数据结构
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数，x/y/z 均为该大小）
    uint32_t tileNum;      // 每个核上总计算数据分块个数
};

#endif  // ADD_CUSTOM_TILING_H
