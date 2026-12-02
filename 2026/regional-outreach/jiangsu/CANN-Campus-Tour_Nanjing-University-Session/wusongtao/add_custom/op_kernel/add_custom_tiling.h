/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 Tiling 数据结构定义，Host 侧与核函数（Kernel）侧共同引用
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量
    uint32_t tileNum;      // 总数据分块数量
};
#endif // ADD_CUSTOM_TILING_H
