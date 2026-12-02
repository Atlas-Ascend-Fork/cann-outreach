/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* shape = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (!shape || !output) {
        return ge::GRAPH_FAILED;
    }
    for (size_t input = 1; input < 3; ++input) {
        const auto* bound = context->GetInputShape(input);
        if (!bound || bound->GetDimNum() != shape->GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < shape->GetDimNum(); ++dim) {
            const int64_t extent = shape->GetDim(dim);
            const int64_t boundExtent = bound->GetDim(dim);
            if (extent >= 0 && boundExtent >= 0 && extent != boundExtent) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    *output = *shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops
