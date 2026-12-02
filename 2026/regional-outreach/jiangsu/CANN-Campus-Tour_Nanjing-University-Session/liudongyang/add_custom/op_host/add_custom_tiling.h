#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// ---------------------------------------------------------------------------
// add_custom 算子的 Tiling 数据结构
//
// 该结构体在 Host 侧 Tiling 函数中填充，并传递到 Kernel 侧使用，
// 因此放在 op_host/ 下，由 Host 与 Kernel 共同引用。
// ---------------------------------------------------------------------------
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数 = N2 * N1）
    uint32_t tileNum;      // 每个 AI Core 上总计算数据分块数量
};

#endif  // ADD_CUSTOM_TILING_H
