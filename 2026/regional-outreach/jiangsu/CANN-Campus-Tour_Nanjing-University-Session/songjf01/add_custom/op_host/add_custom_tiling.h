// =============================================================================
// add_custom 算子 Tiling 数据结构定义
//
// 由 Host 侧 Tiling 函数 (op_host/add_custom.cpp) 填充，
// Kernel 侧实现 (op_kernel/add_custom.cpp) 反序列化后使用，
// 两侧必须保持同一份数据结构定义。
// =============================================================================
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint64_t totalLength;  // 总计算元素个数 (2D 张量为 N2 * N1)
};

#endif  // ADD_CUSTOM_TILING_H
