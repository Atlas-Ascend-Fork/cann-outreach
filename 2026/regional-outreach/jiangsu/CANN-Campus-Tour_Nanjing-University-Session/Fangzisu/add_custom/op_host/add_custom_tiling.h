#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// =============================================================================
// AddCustomTilingData
// Host 侧与 Kernel 侧共享的 Tiling 数据结构。
//   - Host 侧 Tiling 函数将调度信息写入该结构；
//   - Kernel 侧通过 GET_TILING_DATA 将其反序列化为结构体实例后读取字段。
// =============================================================================
struct AddCustomTilingData {
    uint32_t totalLength;  // 待计算的总元素数（x 各维之积，2-D [N2, N1] 即 N2 * N1）
    uint32_t tileNum;      // 每个核上的数据切块数量
};

#endif  // ADD_CUSTOM_TILING_H
