#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeAddCustom(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (inputShape == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeAddCustom(gert::InferDataTypeContext* context)
{
    const ge::DataType inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddCustom)
    .InferShape(InferShapeAddCustom)
    .InferDataType(InferDataTypeAddCustom);

}  // namespace ops
