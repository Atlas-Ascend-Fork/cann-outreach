// Tiling data definition for the add_custom operator.
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength = 0;  // 输入张量的元素总数（N2 * N1）
    uint32_t tileNum = 0;      // 每个 AI Core 上的分块数量
};

#endif  // ADD_CUSTOM_TILING_H
