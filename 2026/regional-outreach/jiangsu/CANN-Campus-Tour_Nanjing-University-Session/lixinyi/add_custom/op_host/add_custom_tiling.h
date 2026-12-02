#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// Host 侧与 Kernel 侧共用的 Tiling 数据结构
// 注意：两侧必须保持内存布局一致（plain struct，无虚函数）
struct AddCustomTilingData {
    uint32_t totalLength;  // 张量元素总个数，即 N2 * N1
    uint32_t tileNum;      // 核内循环搬运/计算次数
};

#endif // ADD_CUSTOM_TILING_H
