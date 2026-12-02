/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 TilingData 定义
 *
 * 该头文件同时被 Host 侧（op_host/add_custom.cpp）和
 * Kernel 侧（op_kernel/add_custom.cpp）引用，保证两侧
 * 对 TilingData 的解析布局一致。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  // 两个输入张量的元素总数（2 维 shape 逐维相乘，如 N2 * N1）
  TILING_DATA_FIELD(uint32_t, totalLength);
  // 每个 AI Core 内按 tileLength 切分的循环次数
  TILING_DATA_FIELD(uint32_t, tileNum);
END_TILING_DATA_DEF

#endif // ADD_CUSTOM_TILING_H
