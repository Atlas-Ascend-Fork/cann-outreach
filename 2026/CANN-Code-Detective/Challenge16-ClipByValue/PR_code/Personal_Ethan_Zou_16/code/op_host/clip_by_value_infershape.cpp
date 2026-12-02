/*! \file clip_by_value_infershape.cpp
 * \brief Shape inference for the same-shape ClipByValue task.
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    const auto* x1 = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    if (x1 == nullptr || y == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t input = 1; input < 3; ++input) {
        const auto* other = context->GetInputShape(input);
        if (other == nullptr || other->GetDimNum() != x1->GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < x1->GetDimNum(); ++dim) {
            if (x1->GetDim(dim) >= 0 && other->GetDim(dim) >= 0 &&
                x1->GetDim(dim) != other->GetDim(dim)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    *y = *x1;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);
} // namespace ops
