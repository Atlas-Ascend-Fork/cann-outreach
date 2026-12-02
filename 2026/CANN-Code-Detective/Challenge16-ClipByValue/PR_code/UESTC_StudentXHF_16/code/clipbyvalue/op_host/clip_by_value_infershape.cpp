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
    const auto* x = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    if (x == nullptr || y == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t input = 1; input < 3; ++input) {
        const auto* bounds = context->GetInputShape(input);
        if (bounds == nullptr || bounds->GetDimNum() != x->GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < x->GetDimNum(); ++dim) {
            if (bounds->GetDim(dim) != x->GetDim(dim)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    *y = *x;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops
