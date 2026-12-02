/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    // 语义：y = clip(x, min, max)，输出形状与 x 相同
    const gert::Shape* x_shape = context->GetInputShape(0);
    if (x_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* y_shape = context->GetOutputShape(0);
    if (y_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *y_shape = *x_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops