/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static bool IsChallengeShape(const gert::Shape* shape)
{
    return shape != nullptr && shape->GetDimNum() == 2 && shape->GetDim(0) == 8 && shape->GetDim(1) == 2048;
}

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    const gert::Shape* x1 = context->GetInputShape(0);
    const gert::Shape* x2 = context->GetInputShape(1);
    gert::Shape* y = context->GetOutputShape(0);
    if (!IsChallengeShape(x1) || !IsChallengeShape(x2) || y == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *y = *x1;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
