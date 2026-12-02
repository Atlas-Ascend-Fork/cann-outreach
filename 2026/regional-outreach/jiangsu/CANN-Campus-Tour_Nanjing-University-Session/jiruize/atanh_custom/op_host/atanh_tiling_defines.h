/**
 * @file atanh_tiling_defines.h
 * @brief atanh 自定义算子 tiling 常量定义
 */

#ifndef ATANH_CUSTOM_TILING_DEFINES_H
#define ATANH_CUSTOM_TILING_DEFINES_H

// float16 元素大小（字节）
#define ATANH_CUSTOM_DTYPE_SIZE 2

// 单核处理元素数阈值：总元素数超过该阈值时启动多核并行
#define ATANH_CUSTOM_SPLIT_THRESHOLD 8192

#endif  // ATANH_CUSTOM_TILING_DEFINES_H
