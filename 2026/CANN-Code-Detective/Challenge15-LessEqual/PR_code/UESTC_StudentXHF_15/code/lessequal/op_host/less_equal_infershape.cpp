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
    const auto* lhs = context->GetInputShape(0);
    const auto* rhs = context->GetInputShape(1);
    auto* output = context->GetOutputShape(0);
    if (lhs == nullptr || rhs == nullptr || output == nullptr || lhs->GetDimNum() != rhs->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t dim = 0; dim < lhs->GetDimNum(); ++dim) {
        if (lhs->GetDim(dim) != rhs->GetDim(dim)) {
            return ge::GRAPH_FAILED;
        }
    }
    *output = *lhs;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
