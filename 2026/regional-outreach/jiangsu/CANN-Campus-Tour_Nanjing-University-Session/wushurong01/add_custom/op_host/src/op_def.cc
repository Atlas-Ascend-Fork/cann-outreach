/**
 * @file op_def.cc
 * @brief AddCustom 算子注册与 shape 推断（Host 侧）
 */
#include "register/opus.h"

#include "tiling.h"

namespace optiling {

Status GetInferShape(const std::vector<om::Tensor> &inputs,
                     const std::vector<om::Tensor> &outputs) {
  const om::Tensor &x = inputs[0];
  const om::Tensor &y = inputs[1];
  const om::Tensor &z = outputs[0];

  if (x.GetDimSize() != 2 || y.GetDimSize() != 2) {
    GELOGE(0, "AddCustom requires x and y to be 2D tensors, "
              "got x dims=%u, y dims=%u",
           x.GetDimSize(), y.GetDimSize());
    return GE_INVALID_VALUE;
  }
  if (x.GetDim(0) != y.GetDim(0) || x.GetDim(1) != y.GetDim(1)) {
    GELOGE(0, "AddCustom requires x and y to have the same shape, "
              "got x=[%u, %u], y=[%u, %u]",
           x.GetDim(0), x.GetDim(1), y.GetDim(0), y.GetDim(1));
    return GE_INVALID_VALUE;
  }

  z.SetDim(x.GetDim(0));
  z.SetDim(x.GetDim(1));
  return GE_SUCCESS;
}

REGISTER_OP(AddCustom)
    .INPUT(x)
    .TYPE_RELATED_TENSOR(x)
    .INPUT(y)
    .TYPE_RELATED_TENSOR(y)
    .OUTPUT(z)
    .TYPE_RELATED_TENSOR(z)
    .SET_SCHEDULER(SchedulerFeature::SCHEDULER_KERNEL)
    .SET_TILING_DEFAULT(TilingAddCustom, TilingData<AddCustomTiling>)
    .INFER_SHAPE(GetInferShape);

}  // namespace optiling
