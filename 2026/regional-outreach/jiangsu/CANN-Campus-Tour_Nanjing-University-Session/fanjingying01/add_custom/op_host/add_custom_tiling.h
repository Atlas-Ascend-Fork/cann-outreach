/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 Tiling 数据结构定义。
 *
 * Tiling 数据由 Host 侧计算，经 Tiling 接口传递给 Kernel 侧。
 * 两侧的结构定义（字段、顺序、类型）必须严格保持一致。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

namespace optiling {

/**
 * @brief add_custom 的 Tiling 数据
 *
 * 算子：z = x + y，2 维 [N2, N1]，float16，ND 格式
 *
 * 字段说明：
 *   blockDim          数据总元素数（N2 * N1）
 *   tileLimit         每个 tile 处理的元素数（受 UB 容量约束）
 *   tileNum           按 tileLimit 切分后的总 tile 数
 *   tileOffset        本核处理的 tile 全局起始偏移（元素）
 *   basicBlockNum     基本块个数（向量块调度用）
 *   basicBlockLimit   单核可处理的基本块上限
 */
struct AddCustomTilingData {
  int32_t blockDim;
  int32_t tileLimit;
  int32_t tileNum;
  int32_t tileOffset;
  int32_t basicBlockNum;
  int32_t basicBlockLimit;
};

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
