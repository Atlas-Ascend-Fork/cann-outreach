// atanh 算子 tiling 数据结构
// Host 侧负责计算并填充, Kernel 侧读取用于多核切分
#ifndef OP_HOST_ATANH_TILING_H
#define OP_HOST_ATANH_TILING_H

#include <cstdint>

struct AtanhTiling {
  uint32_t totalSize;    // 元素总数 (N4 * N3 * N2 * N1)
  uint32_t coreCount;    // 参与计算的 AICore 数
  uint32_t perCoreSize;  // 每核处理元素数 (向上取整)
};

#endif  // OP_HOST_ATANH_TILING_H
