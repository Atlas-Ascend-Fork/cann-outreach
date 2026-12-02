/**
 * @file add_custom_tiling.h
 * @brief AddCustom（add_custom）算子 TilingData 数据结构定义
 *
 * Tiling 数据结构由 Host 侧与 Kernel 侧共享：
 * Host 侧 Tiling 函数负责计算并写入调度参数，Kernel 侧在核函数入口读取。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子的 Tiling 数据
 */
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数，x 与 y 形状相同）
    uint32_t tileNum;      // 每个核（block）上总计算数据分块个数
};

#endif // ADD_CUSTOM_TILING_H
