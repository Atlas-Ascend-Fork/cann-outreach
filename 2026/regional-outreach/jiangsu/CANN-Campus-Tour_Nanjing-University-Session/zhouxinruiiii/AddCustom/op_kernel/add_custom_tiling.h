#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// Tiling 数据结构：把 Host 侧计算好的调度信息传递给 Kernel 侧执行。
// 该头文件同时被 Host 侧（op_host）与核函数（Kernel）侧引用，
// 因此只能使用标准 C++ 语法，不能依赖 CANN 私有头文件。
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数 = N2 * N1）
    uint32_t tileNum;      // 每个核上总数据分块数量
};

#endif  // ADD_CUSTOM_TILING_H
