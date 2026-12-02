// Tiling结构体定义的头文件（host / kernel 共用）
#pragma once

#include <cstdint>

struct InplaceRsqrtTilingData {
    uint32_t totalLength;  // 输入 self 的元素总数 N4*N3*N2*N1
    uint32_t tileLength;   // 单个 Tile 的元素个数（host 侧按 16KB UB 计算）
};
