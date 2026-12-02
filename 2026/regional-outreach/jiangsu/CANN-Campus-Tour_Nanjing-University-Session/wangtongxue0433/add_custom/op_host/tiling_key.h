/**
 * @file tiling_key.h
 * @brief add_custom 算子 tiling 数据结构定义（Host / Kernel 共用）
 *
 * 该结构体的内存布局必须在 Host 侧与 Kernel 侧保持完全一致:
 *   - Host 侧 (add_custom_tiling.cpp) 负责计算并写入 GM;
 *   - Kernel 侧 (op_kernel/add_custom.cpp) 负责读取并使用。
 */
#ifndef ADD_CUSTOM_TILING_KEY_H
#define ADD_CUSTOM_TILING_KEY_H

#include <cstdint>

/**
 * @brief add_custom tiling 数据
 */
struct TilingData {
    uint32_t totalBlockCnt;     ///< 数据块总数 (按当前核数划分)
    uint32_t curBlockDimCount;  ///< 每个数据块的元素个数
    int32_t  curBlockOffset;    ///< 当前核处理数据的起始元素偏移 (单核处理时为 0)
};

#endif  // ADD_CUSTOM_TILING_KEY_H
