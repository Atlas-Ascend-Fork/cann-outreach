/**
 * @file relu_tiling.h
 * @brief Relu 算子 Tiling 参数定义
 *
 * Tiling 参数由 Host 侧 TilingFunc 计算,经 Tiling 缓冲区传递给 Kernel 侧,
 * 用于指导数据在多个 AI Core 之间的切分与 UB 分块搬运。
 * 本文件被 op_host/relu.cpp 与 op_kernel/relu.cpp 共同引用。
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
// 定义 TilingData 类:自动生成字段读写接口(set_xxx)与序列化接口(SaveToBuffer/GetDataSize)
BEGIN_TILING_DATA_DEF(ReluTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 输入数据总元素个数 = N4*N3*N2*N1
END_TILING_DATA_DEF;

// 注册算子 TilingData 类到 Relu 算子
REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData);
}  // namespace optiling
#endif  // RELU_TILING_H
