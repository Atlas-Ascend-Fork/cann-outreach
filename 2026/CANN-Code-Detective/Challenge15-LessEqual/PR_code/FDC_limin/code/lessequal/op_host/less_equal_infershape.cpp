/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual operator shape inference
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    const gert::Shape* x1Shape = context->GetInputShape(0);
    if (x1Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* x2Shape = context->GetInputShape(1);
    if (x2Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // LessEqual is an element-wise operator, the output shape equals the input shape.
    *yShape = *x1Shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
