#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

// add_custom 算子的 Tiling 结构体定义。
// 字段按声明顺序序列化到 RawTilingData，Kernel 侧按相同顺序读取。
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 张量元素总个数（N2 * N1）
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 每个 AI Core 内部循环的次数
END_TILING_DATA_DEF;

#endif // ADD_CUSTOM_TILING_H
