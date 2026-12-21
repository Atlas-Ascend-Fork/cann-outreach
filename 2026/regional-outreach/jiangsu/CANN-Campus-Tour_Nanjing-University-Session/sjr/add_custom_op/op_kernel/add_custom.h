/**
 * add_custom 算子头文件
 * 定义算子接口和常量
 */

#ifndef ADD_CUSTOM_H
#define ADD_CUSTOM_H

#include "kernel_operator.h"

// Tiling 参数结构
struct AddCustomTilingParams {
    uint32_t totalLength;   // 总元素数 N2 * N1
    uint32_t tileNum;        // tile 数量
    uint32_t n1;             // 列数
    uint32_t n2;             // 行数
};

// 算子常量
constexpr uint32_t ADD_CUSTOM_TILE_LENGTH = 1024;
constexpr uint32_t ADD_CUSTOM_MAX_TILE_NUM = 65535;

#endif // ADD_CUSTOM_H