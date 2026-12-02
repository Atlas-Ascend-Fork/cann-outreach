/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 Tiling 数据结构定义，供 Host 侧与 Kernel 侧共同引用。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

namespace optiling {

/**
 * AddCustom 算子 Tiling 数据结构
 */
struct AddCustomTiling {
    uint32_t totalLength;  // 总计算数据量（元素个数）
};

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
