/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共用）
 *
 * 本文件存放于 op_host/ 目录：
 *   - Host 侧 Tiling 函数（见 add_custom.cpp 中 optiling::TilingFunc）负责填充；
 *   - Kernel 侧入口函数通过 REGISTER_TILING_DEFAULT(AddCustomTilingData) 注册后，
 *     使用 GET_TILING_DATA 读取 totalLength / tileNum 字段。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * add_custom 算子 Tiling 数据结构（标准 C++ 结构体）
 */
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数，x、y、z 三张量大小相同）
    uint32_t tileNum;      // 每个核上总计算数据分块数量
};

#endif  // ADD_CUSTOM_TILING_H
