#ifndef ADD_CUSTOM_TILING_DATA_H
#define ADD_CUSTOM_TILING_DATA_H

#include <cstdint>

// Host 与 Kernel 共用的 Tiling 数据结构，必须保持布局一致。
struct AddCustomTilingData {
    uint32_t totalLength;  // 张量元素总数 N2 * N1
    uint32_t tileLength;   // 单核内每块最多处理的元素数
};

#endif  // ADD_CUSTOM_TILING_DATA_H
