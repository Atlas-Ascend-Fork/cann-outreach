#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// add_custom 算子的 Tiling 数据结构，Host 侧与 Kernel 侧共享。
// Host 侧 Tiling 计算调度信息后，通过该结构体传递给 Kernel 侧执行。
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数），即 N2 * N1
    uint32_t tileNum;      // 每个核上数据分块的个数
};

#endif  // ADD_CUSTOM_TILING_H
