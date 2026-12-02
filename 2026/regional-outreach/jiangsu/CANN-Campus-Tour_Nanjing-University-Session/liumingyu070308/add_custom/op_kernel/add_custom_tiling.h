// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 输入张量总元素数（N2 * N1）
    uint32_t tileNum;      // 每核分块数
};
