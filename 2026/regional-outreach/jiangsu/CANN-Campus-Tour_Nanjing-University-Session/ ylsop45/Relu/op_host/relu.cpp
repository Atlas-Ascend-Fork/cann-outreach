#include <register_op.h>
#include <graph.h>
#include <unordered_map>

namespace ge {

/**
 * Relu 算子 Host 侧注册
 * 输入: x  (float16, 4 维 ND, [N4, N3, N2, N1])
 * 输出: y  (float16, 同输入 shape)
 * 计算: y = max(0, x)
 */
static graphStatus InferShapeForRelu(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return graphFailed;
    }
    gert::Shape *outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return graphFailed;
    }
    *outputShape = *inputShape;
    return graphSuccess;
}

static graphStatus InferDataTypeForRelu(gert::InferDataTypeContext *context)
{
    const auto inputDtype = context->GetInputDataType(0);
    if (inputDtype != ge::DT_FLOAT16) {
        return graphFailed;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return graphSuccess;
}

} // namespace ge

namespace ops {
// 注册 Relu 算子：一个输入 x，一个输出 y
REG_OP(Relu)
    .INPUT(x, Tensor({({-2, })}))
    .OUTPUT(y, Tensor({({-2, })}))
    .ATTR(dtype, AttrValue::DT_FLOAT16)
    .OP_END_FACTORY_REG(Relu)
} // namespace ops
