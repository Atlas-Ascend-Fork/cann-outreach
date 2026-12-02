// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength; // 待处理数据总长度（单位：元素个数），例如 N2 * N1
    uint32_t tileNum;     // 单核内将数据进一步切分为多少块（Tile）
};
