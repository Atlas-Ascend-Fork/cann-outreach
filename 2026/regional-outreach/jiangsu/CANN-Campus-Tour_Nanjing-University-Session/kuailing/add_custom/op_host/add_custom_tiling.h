/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构（host / device 共享）
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

namespace add_custom {

// 本算子无复杂切分，Tiling 只需向 kernel 传递元素总数
struct TilingData {
    uint32_t size{0};  // 输入元素总数（fp16 元素个数，= N2 * N1）
};

}  // namespace add_custom

#endif  // ADD_CUSTOM_TILING_H
