#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// Relu 算子 TilingData 定义
// 输入为 4 维 Shape [N4, N3, N2, N1]，float16，ND 格式
BEGIN_TILING_DATA_DEF(ReluTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 输入总元素个数（4 维展平后）
TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 每个 AI Vector Core 内部分块个数
END_TILING_DATA_DEF;

// 将 TilingData 结构注册到 Relu 算子
REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData)
} // namespace optiling

#endif // RELU_TILING_H
