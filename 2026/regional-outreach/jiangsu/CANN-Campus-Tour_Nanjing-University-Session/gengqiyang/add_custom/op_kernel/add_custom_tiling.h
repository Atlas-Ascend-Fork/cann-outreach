/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Host / Kernel 两侧共享的 Tiling 数据结构定义
 *
 * Tiling 负责将 Host 侧的调度信息（数据总量、分块数）传递到核函数（Kernel）侧执行，
 * 因此该结构体必须放在 Host 与 Kernel 都能引用的位置（本工程放在 op_kernel 下，
 * op_host 通过相对路径 #include "../op_kernel/add_custom_tiling.h" 引用）。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子的 Tiling 数据
 *
 * 与 Kernel 侧的配套约束（Kernel 侧 Init 中通过断言强制校验）：
 *   totalLength / GetBlockNum() / tileNum / BUFFER_NUM == STATIC_TILE_LENGTH
 * 按默认常量 NUM_BLOCKS=8、TILE_NUM=8、BUFFER_NUM=2、STATIC_TILE_LENGTH=128，
 * 要求 totalLength == 8 * 8 * 2 * 128 = 16384（即输入 shape 元素总数为 16384，
 * 如 2D shape (8, 2048)）。
 */
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（输入张量元素总数）
    uint32_t tileNum;      // 每个核需要计算的数据块个数
};

#endif  // ADD_CUSTOM_TILING_H
