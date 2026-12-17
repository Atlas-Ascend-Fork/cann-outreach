/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual requires matching input shapes, without broadcasting.
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    const gert::Shape* x1 = context->GetInputShape(0);
    const gert::Shape* x2 = context->GetInputShape(1);
    gert::Shape* y = context->GetOutputShape(0);
    if (x1 == nullptr || x2 == nullptr || y == nullptr || x1->GetDimNum() != x2->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < x1->GetDimNum(); ++i) {
        if (x1->GetDim(i) != x2->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    *y = *x1;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);
} // namespace ops
