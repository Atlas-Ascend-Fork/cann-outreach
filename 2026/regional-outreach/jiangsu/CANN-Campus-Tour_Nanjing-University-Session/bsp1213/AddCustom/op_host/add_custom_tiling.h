#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include <cstdint>

// Host 侧 Tiling 与 Kernel 侧核函数共用的 Tiling 数据结构
struct AddCustomTilingData {
    uint32_t totalLength; // 总计算数据量(元素个数), 即 N2 * N1
    uint32_t tileNum;     // 单核内数据分块数
};
#endif // ADD_CUSTOM_TILING_H
