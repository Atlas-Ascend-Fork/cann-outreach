/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue operator shape inference
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* minShape = context->GetInputShape(1);
    if (minShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* maxShape = context->GetInputShape(2);
    if (maxShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // ClipByValue is an element-wise operator, the output shape equals the input shape.
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops