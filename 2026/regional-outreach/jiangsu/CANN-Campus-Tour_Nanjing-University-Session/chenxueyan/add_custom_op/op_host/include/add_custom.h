#pragma once

#include <cstdint>

#include "register/op_def_register.h"
#include "tiling.h"

#include "add_custom_tiling.h"

namespace ge {

/**
 * @brief 输出 shape 推导：z 与 x 的 shape、dtype、format 一致（逐元素加）
 */
ge::Status AddCustomInferShape(SingleProcessorNode &node);

/**
 * @brief tiling 计算：将一维化的元素总数切分为若干 block
 * @param tiling 输出 tiling 数据
 * @param x      输入张量 x
 * @param y      输入张量 y
 * @param z      输出张量 z
 */
void AddCustomTiling(AddCustomTilingData &tiling, const Tensor &x, const Tensor &y, Tensor &z);

}  // namespace ge
