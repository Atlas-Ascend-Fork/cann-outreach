#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数）
    uint32_t tileNum;      // 每个 block 内的数据分块数量
};

#endif  // ADD_CUSTOM_TILING_H
