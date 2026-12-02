// add_custom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共享）
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数）
    uint32_t tileNum;      // 每个AICore的总分块数量
};

#endif  // ADD_CUSTOM_TILING_H
