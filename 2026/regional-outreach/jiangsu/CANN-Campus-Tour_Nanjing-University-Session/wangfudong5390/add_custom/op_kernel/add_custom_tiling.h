/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 Tiling 数据结构，供 Host 侧与 Kernel 侧共同引用。
 *
 * 说明：
 * - totalLength：输入张量 x 的元素总数，按 float16 计；
 * - tileNum：每个 AIV Block 内部分块数量，用于控制流水线深度与 UB 占用。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素数）
    uint32_t tileNum;      // 每个 Block 内部分块数量
};

#endif  // ADD_CUSTOM_TILING_H
