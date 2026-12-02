/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义
 *
 * Tiling 负责将 Host 侧的调度信息（总计算数据量、分块数）传递到核函数侧执行。
 * 该头文件由 Host 侧（op_host/add_custom.cpp）和核函数侧（op_kernel/add_custom.cpp）共同引用。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include <cstdint>

/**
 * add_custom 算子 Tiling 参数
 */
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量
    uint32_t tileNum;      // 每个核上总计算数据分块个数
};
#endif // ADD_CUSTOM_TILING_H
