#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// Tiling 数据结构：Host 侧与 Kernel 侧共享
// Tiling 负责将 Host 侧的调度信息（数据总量）传递到核函数侧执行
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（x、y、z 的元素总数，即 N2 * N1）
};

#endif  // ADD_CUSTOM_TILING_H
