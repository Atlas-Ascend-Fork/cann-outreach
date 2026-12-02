/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 host / device 共享的 Tiling 数据结构
 *
 * 主机侧在 Process() 中填充，设备侧在核函数入口通过 Init() 读取。
 * 两侧内存布局必须严格一致（POD 结构，无填充差异）。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief 传递给设备核的 Tiling 数据
 */
struct AddCustomTilingData {
    int32_t totalSize;     ///< 张量总元素个数 (N2 * N1)
    int32_t blockSize;     ///< 每个满块的元素个数
    int32_t blockCount;    ///< 分块总数 = ceil(totalSize / blockSize)
    int32_t lastBlockSize; ///< 最后一个（可能不满）块的元素个数
};

#endif // ADD_CUSTOM_TILING_H
