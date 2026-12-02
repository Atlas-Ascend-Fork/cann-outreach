/**
 * @file    add_custom.cpp
 * @brief   add_custom operator - host-side operator definition.
 *
 * Registers the add_custom operator: inputs x, y; output z;
 * element-wise addition z = x + y for float16, 2-D [N2, N1] ND tensors.
 */

#include "register/op_def_registry.h"

namespace optiling {
// Forward declaration of the tiling function (defined in add_custom_tiling.cpp).
void AddCustomTilingFunc(aclnn::OpDesc *opDesc);
}

/**
 * @brief Shape inference: output z has the same shape as input x (element-wise).
 */
static bool AddCustomInferShape(const std::vector<ge::TensorDescription> &inputs,
                                std::vector<ge::TensorDescription> &outputs)
{
    outputs[0].SetShape(inputs[0].GetShape());
    return true;
}

/**
 * @brief Data-type inference: output z has the same dtype as input x.
 */
static bool AddCustomInferDataType(const std::vector<ge::TensorDescription> &inputs,
                                   std::vector<ge::TensorDescription> &outputs)
{
    outputs[0].SetDataType(inputs[0].GetDataType());
    return true;
}

/**
 * @brief Format inference: output z keeps the input format (ND).
 */
static bool AddCustomInferFormat(const std::vector<ge::TensorDescription> &inputs,
                                 std::vector<ge::TensorDescription> &outputs)
{
    outputs[0].SetFormat(inputs[0].GetFormat());
    return true;
}

REGISTER_OPERATOR(
    AddCustom,
    OpDef::HasInput("x")
        .HasInput("y")
        .HasOutput("z")
        .SetPartialShapeInferFunc(AddCustomInferShape)
        .SetPartialDataTypeInferFunc(AddCustomInferDataType)
        .SetPartialFormatInferFunc(AddCustomInferFormat)
        .SetTiling(optiling::AddCustomTilingFunc)
        .Build());
