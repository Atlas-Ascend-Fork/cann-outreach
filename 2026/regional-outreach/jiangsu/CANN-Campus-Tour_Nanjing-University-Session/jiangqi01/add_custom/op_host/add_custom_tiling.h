/**
 * add_custom 算子 Tiling 数据结构
 *
 * Host 侧根据输入 Shape 计算切分参数，填入该结构后作为参数传给 Kernel。
 * 注意：结构体布局需与 Kernel 侧保持一致。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength = 0;  // 元素总个数 = N2 * N1
    uint32_t numBlocks = 0;    // 启动的 AI Core 个数
    uint32_t blockLength = 0;  // 每个 AI Core 负责的元素个数
    uint32_t tileNum = 0;      // 每个 AI Core 内的 tile 数量
    uint32_t tileLength = 0;   // 单次 CopyIn 的元素个数（half 下需为 16 的倍数）
};

#endif  // ADD_CUSTOM_TILING_H
