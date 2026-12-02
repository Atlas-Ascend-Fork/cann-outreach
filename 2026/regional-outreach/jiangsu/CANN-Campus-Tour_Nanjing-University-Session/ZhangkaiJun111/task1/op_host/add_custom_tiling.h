/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 TilingData 定义（host 与 kernel 共享）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

struct AddCustomTilingData {
    uint32_t totalLength;  // 张量元素总数 N2 * N1
    uint32_t blockDim;     // 使用的 AI Core 个数
};

#endif  // ADD_CUSTOM_TILING_H
