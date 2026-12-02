/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 Tiling 数据结构（op_host 与 op_kernel 共用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "kernel_tiling/kernel_tiling.h"

constexpr uint32_t ADD_CUSTOM_TILING_MAX_BYTES = 128;

struct AddCustomTilingData : public TilingData {
    int64_t totalSize;  // 输出张量元素总数 (N2 * N1)
    int64_t shape[2];   // 输出形状 [N2, N1]
};

#endif  // ADD_CUSTOM_TILING_H
