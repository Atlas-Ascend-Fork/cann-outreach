/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual shape and output dtype inference
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    const auto* x1 = context->GetInputShape(0);
    const auto* x2 = context->GetInputShape(1);
    auto* y = context->GetOutputShape(0);
    if (x1 == nullptr || x2 == nullptr || y == nullptr) return ge::GRAPH_FAILED;
    if (x1->GetDimNum() != x2->GetDimNum()) return ge::GRAPH_FAILED;
    for (size_t d = 0; d < x1->GetDimNum(); ++d) {
        if (x1->GetDim(d) != x2->GetDim(d)) return ge::GRAPH_FAILED;
    }
    *y = *x1;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeLessEqual(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BOOL);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual).InferDataType(InferDataTypeLessEqual);
} // namespace ops
