/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static bool IsSameShape(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* x1Shape = context->GetInputShape(0);
    const gert::Shape* x2Shape = context->GetInputShape(1);
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (x1Shape == nullptr || x2Shape == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 本题输入约束为相同 ND shape，不实现 PyTorch 的广播语义。
    if (!IsSameShape(*x1Shape, *x2Shape)) {
        return ge::GRAPH_FAILED;
    }

    *outputShape = *x1Shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
