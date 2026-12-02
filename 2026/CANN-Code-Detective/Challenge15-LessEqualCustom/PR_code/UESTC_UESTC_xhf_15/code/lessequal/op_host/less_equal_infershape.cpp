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
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    auto* y = context->GetOutputShape(0);
    if (!a || !b || !y || a->GetDimNum() != b->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t dim = 0; dim < a->GetDimNum(); ++dim) {
        if (a->GetDim(dim) >= 0 && b->GetDim(dim) >= 0 && a->GetDim(dim) != b->GetDim(dim)) {
            return ge::GRAPH_FAILED;
        }
    }
    *y = *a;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
