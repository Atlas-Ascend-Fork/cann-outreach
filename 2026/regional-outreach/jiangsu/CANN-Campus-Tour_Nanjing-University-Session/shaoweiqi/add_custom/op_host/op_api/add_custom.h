/**
 * @file add_custom.h
 * @brief add_custom 算子 torch 扩展接口声明
 *
 * 供 Python 侧通过 PyTorch 自定义算子机制调用:
 *   import torch
 *   torch.ops.load_library("libadd_custom.so")
 *   z = torch.ops.add_custom.add_custom(x, y)
 */

#ifndef ADD_CUSTOM_OP_API_H
#define ADD_CUSTOM_OP_API_H

#include <torch/extension.h>

/**
 * @brief 逐元素加法: z = x + y
 *
 * @param[in]  x  输入张量, float16, 2 维 [N2, N1], ND 格式
 * @param[in]  y  输入张量, float16, 2 维 [N2, N1], ND 格式
 * @return 结果张量 z, float16, 2 维 [N2, N1], ND 格式
 */
torch::Tensor add_custom(const torch::Tensor &x, const torch::Tensor &y);

#endif  // ADD_CUSTOM_OP_API_H
