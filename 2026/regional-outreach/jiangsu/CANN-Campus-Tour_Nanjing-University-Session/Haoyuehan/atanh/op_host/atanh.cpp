#include "atanh.h"

#include <memory>

#include "graph/utils/ge_utils.h"
#include "register/op_def_registry.h"

namespace ge {

namespace {
constexpr int32_t DIM_NUM_4D = 4;  // 仅支持 4 维 [N4, N3, N2, N1]
}

Atanh::Atanh(const char *name) : OpDef(name) {}

// 输出 shape 与输入 x 保持一致（逐元素运算）
Status Atanh::InferShape(SheetInferShapeContext *context) const
{
  const auto &xDesc = context->GetInputDesc(0);
  const auto &xShape = xDesc.GetShape();

  if (xShape.GetDimNum() != DIM_NUM_4D) {
    GELOGE(ge::PARAM_INVALID, "atanh: 输入 x 必须为 4 维, 实际为 %u 维",
           static_cast<uint32_t>(xShape.GetDimNum()));
    return ge::FAILED;
  }

  auto yDesc = std::make_shared<ge::graph::TensorDesc>();
  yDesc->SetShape(xShape);
  yDesc->SetFormat(xDesc.GetFormat());
  context->SetOutputDesc(0, yDesc);
  return ge::SUCCESS;
}

// 输入输出均为 float16
Status Atanh::InferDataType(SheetInferDataTypeContext *context) const
{
  const auto &xDesc = context->GetInputDesc(0);
  if (xDesc.GetDataType() != ge::DT_FLOAT16) {
    GELOGE(ge::PARAM_INVALID, "atanh: 输入 x 必须为 float16");
    return ge::FAILED;
  }
  context->SetOutputDataType(0, ge::DT_FLOAT16);
  return ge::SUCCESS;
}

}  // namespace ge

// 算子注册: 算子名为 atanh
static Atanh atanh_op("atanh");
