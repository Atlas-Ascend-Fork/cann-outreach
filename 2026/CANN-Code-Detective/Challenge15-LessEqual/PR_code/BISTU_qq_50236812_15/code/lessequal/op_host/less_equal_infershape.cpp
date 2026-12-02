/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    const gert::Shape* x2_shape = context->GetInputShape(1);
    gert::Shape* y_shape = context->GetOutputShape(0);
    if (x1_shape == nullptr || x2_shape == nullptr || y_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (x1_shape->GetDimNum() != x2_shape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < x1_shape->GetDimNum(); ++i) {
        if (x1_shape->GetDim(i) != x2_shape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    *y_shape = *x1_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
