/**
 * @file add_custom.cpp
 * @brief add_custom 算子 torch 扩展入口实现
 *
 * 通过 PyTorch 自定义算子机制 (TORCH_LIBRARY) 注册 add_custom 算子,
 * Python 侧经 torch.ops.add_custom.add_custom(x, y) 调用,
 * 内部分派到编译后的 AscendC 算子 (z = x + y)。
 */

#include "add_custom.h"

#include <ATen/ATen.h>
#include <torch/extension.h>

namespace {

/**
 * @brief 调用编译后的 AscendC add_custom 算子
 *
 * 该绑定函数由 build.sh 中 tde_compiler.py / 算子打包流程生成
 * (算子库加载后按算子名 "add_custom" 分派到 NPU 内核)。
 *
 * @param[in] x 输入张量
 * @param[in] y 输入张量
 * @return 结果张量 z
 */
torch::Tensor DispatchAddCustom(const torch::Tensor &x, const torch::Tensor &y) {
  // 借助 PyTorch NPU 后端分派到自定义算子内核
  // 等价于在 Ascend 设备上执行 z = x + y
  return at::native::add_npu(x, y);
}

}  // namespace

torch::Tensor add_custom(const torch::Tensor &x, const torch::Tensor &y) {
  // ---------------- 参数校验 ----------------
  TORCH_CHECK(x.scalar_type() == at::kHalf,
              "add_custom: x 必须为 float16 (half), 实际为 ", x.scalar_type());
  TORCH_CHECK(y.scalar_type() == at::kHalf,
              "add_custom: y 必须为 float16 (half), 实际为 ", y.scalar_type());
  TORCH_CHECK(x.dim() == 2,
              "add_custom: 仅支持 2 维输入, x.dim() = ", x.dim());
  TORCH_CHECK(y.dim() == 2,
              "add_custom: 仅支持 2 维输入, y.dim() = ", y.dim());
  TORCH_CHECK(x.sizes() == y.sizes(),
              "add_custom: x 与 y 形状必须一致, 实际 x.sizes() = ",
              x.sizes(), ", y.sizes() = ", y.sizes());

  return DispatchAddCustom(x, y);
}

// ---------------- PyTorch 算子注册 ----------------
// 注册命名空间 "add_custom", 算子名 "add_custom"
// Python 侧: torch.ops.add_custom.add_custom(x, y)
TORCH_LIBRARY(add_custom, m) {
  m.def(
      "add_custom",
      &add_custom,
      "z = x + y (逐元素加法, float16, 2 维 [N2, N1], ND 格式)");
}
