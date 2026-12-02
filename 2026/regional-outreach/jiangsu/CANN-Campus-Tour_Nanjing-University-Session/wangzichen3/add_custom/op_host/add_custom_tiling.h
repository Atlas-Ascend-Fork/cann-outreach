// =============================================================================
// add_custom 算子 Tiling 数据结构定义文件
//
// 该结构体由 Host 侧 Tiling 函数写入，Kernel 侧读取，用于完成数据切分与调度：
//   - totalLength: 输入张量 x 的总元素个数（2D 形状 [N2, N1] 时为 N2 * N1）；
//   - blockNum    : 参与计算的 AI Core 数量（与 Tiling 中 SetSimdNumBlocks 一致）。
//
// Host 侧与 Kernel 侧共同引用本文件，保证两侧 Tiling 数据布局完全一致。
// =============================================================================
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 待计算的总数据量（元素个数）
    uint32_t blockNum;     // 参与计算的 AI Core 数量
};

#endif  // ADD_CUSTOM_TILING_H
