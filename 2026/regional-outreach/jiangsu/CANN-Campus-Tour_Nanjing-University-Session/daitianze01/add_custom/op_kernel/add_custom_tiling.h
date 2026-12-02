#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// Host 侧与 Kernel 侧共用的 Tiling 数据结构。
// Tiling 负责将 Host 侧计算出的调度信息（数据总量、分块数）传递给核函数。
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数）
    uint32_t tileNum;      // 每个核上总计算数据分块个数
};

#endif  // ADD_CUSTOM_TILING_H
