/**
 * @file atanh_tiling.h
 * @brief atanh 算子 Tiling 常量定义
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "atanh.h"

namespace optiling {

/**
 * @brief 单个 block 处理的元素个数（float16 元素数）
 */
constexpr uint32_t BLOCK_SIZE = 8 * 1024;

/**
 * @brief 单次向量计算处理的元素个数（float16 元素数），须为 16 的整数倍
 */
constexpr uint32_t VECTOR_SIZE = 4 * 1024;

}  // namespace optiling

#endif  // ATANH_TILING_H
