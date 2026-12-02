#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// AddCustom 算子 TilingData 定义
// Host 侧 TilingFunc 填充, Kernel 侧通过 GET_TILING_DATA 读取
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD(uint32_t, totalLength)  // 张量元素总数 numel(x) == numel(y) == numel(z)
  TILING_DATA_FIELD(uint32_t, tileLength)   // 单个 tile 的元素个数(按 16 元素对齐, 便于 GM/UB 搬移)
END_TILING_DATA_DEF;

#endif  // ADD_CUSTOM_TILING_H
