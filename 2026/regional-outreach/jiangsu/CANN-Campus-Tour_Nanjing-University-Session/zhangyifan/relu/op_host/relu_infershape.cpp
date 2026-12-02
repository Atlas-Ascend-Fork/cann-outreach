/**
 * Relu 算子 shape 推导：输出 shape 与输入 shape 完全一致（4 维 [N4, N3, N2, N1]）
 */
#include "register/op_impl_registry.h"
#include "register/op_def_registry.h"

namespace ops {

static ge::graphStatus InferShapeRelu(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (inputShape->GetDimNum() != 4) {
        // 约束：输入必须是 4 维 [N4, N3, N2, N1]
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(Relu)
    .InferShape(InferShapeRelu)
    .InferDataType([](gert::InferDataTypeContext *context) -> ge::graphStatus {
        context->SetOutputDataType(0, context->GetInputDataType(0));
        return ge::GRAPH_SUCCESS;
    });

} // namespace ops
