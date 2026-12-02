/**
 * @file add_custom_tiling.h
 *
 * AddCustom 算子 Tiling 数据结构定义，Host 侧与 Kernel 侧共同引用。
 *
 * Tiling 负责将 Host 侧的调度信息（数据总量、分块数量）传递到
 * Kernel 侧执行。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数，= N2 * N1）
    uint32_t tileNum;      // 每个核上总数据分块数量
};

#endif  // ADD_CUSTOM_TILING_H
