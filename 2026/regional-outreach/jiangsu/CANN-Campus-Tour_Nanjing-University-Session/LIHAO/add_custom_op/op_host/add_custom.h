/**
 * @file    add_custom.h
 * @brief   add_custom 算子 Host 侧声明
 *
 * 包含 Shape 推导类、Tiling 解析类、Tiling 计算类声明，
 * 以及算子原型注册（REGISTER_OP）。
 */
#ifndef ADD_CUSTOM_H
#define ADD_CUSTOM_H

#include "register/op_def_registry.h"
#include "tiling/platform.h"

using namespace ge;

namespace ge {
/**
 * @brief 推导输出张量 Shape
 *
 * add_custom 为逐元素运算，输出 z 与输入 x 形状相同。
 */
class AddCustomInferShape : public InferenceFuncWithApi {
 public:
  AddCustomInferShape() {}
  ~AddCustomInferShape() override {}
  Status Run() override;
};

/**
 * @brief 解析 Tiling 数据
 *
 * 在 Tiling 计算之后执行，用于校验 Tiling 数据的有效性。
 */
class AddCustomParseTiling : public ParseTilingFuncWithApi {
 public:
  AddCustomParseTiling() {}
  ~AddCustomParseTiling() override {}
  Status Run() override;
};
}  // namespace ge

namespace optiling {
/**
 * @brief add_custom 算子 Tiling 计算类
 *
 * 类名需满足命名约定：算子类型名 + "Tiling"（AddCustom -> AddCustomTiling），
 * GEN_TILING_FOR_INNER 依据该约定自动关联。
 */
class AddCustomTiling : public AscendC::Tiling {
 public:
  AddCustomTiling() {}
  ~AddCustomTiling() {}
  using AscendC::Tiling::Process;
  void Process(AscendC::TilingData *tiling) override;
};
}  // namespace optiling

namespace ops {
/**
 * @brief 算子原型注册
 *
 * x、y、z 均为 float16 / ND 格式；z 为输出张量。
 */
REGISTER_OP(AddCustom)
    .INPUT(x)
    .INPUT(y)
    .OUTPUT(z)
    .INFER_SHAPE(AddCustomInferShape)
    .PARSE_TILING(AddCustomParseTiling)
    .GEN_TILING(GEN_TILING_FOR_INNER)
    .REGISTRY(default_registry);
}  // namespace ops

#endif  // ADD_CUSTOM_H
