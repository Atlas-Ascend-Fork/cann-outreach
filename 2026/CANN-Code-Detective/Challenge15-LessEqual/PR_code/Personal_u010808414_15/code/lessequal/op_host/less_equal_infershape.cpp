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
    const auto* first = context->GetInputShape(0);
    const auto* second = context->GetInputShape(1);
    auto* output = context->GetOutputShape(0);
    if (first == nullptr || second == nullptr || output == nullptr || first->GetDimNum() != second->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < first->GetDimNum(); ++i) {
        if (first->GetDim(i) != second->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    *output = *first;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
