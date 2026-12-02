/*
 * add_custom 算子 Tiling 数据结构定义。
 * 该头文件同时被 Host 侧（op_host）与 Device 侧（op_kernel）引用，
 * 因此两侧对 Tiling 数据的内存布局保持一致。
 */
#ifndef ADD_CUSTOM_TILING_H_
#define ADD_CUSTOM_TILING_H_

#include "kernel_tiling/kernel_tiling.h"

BEGIN_TILING_DEF_NOVERIFY(AddCustomTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength);    // 张量元素总数
    TILING_DATA_FIELD(uint32_t, tileLength);     // 单个 tile 的元素个数（按 32B 对齐）
    TILING_DATA_FIELD(uint32_t, numTiles);       // 全部 tile 数量
    TILING_DATA_FIELD(uint32_t, tileNumPerCore); // 每个 AI Core 处理的 tile 数量
    TILING_DATA_FIELD(uint32_t, blockDim);       // 实际使用的 AI Core 数量
END_TILING_DEF;

#endif // ADD_CUSTOM_TILING_H_
