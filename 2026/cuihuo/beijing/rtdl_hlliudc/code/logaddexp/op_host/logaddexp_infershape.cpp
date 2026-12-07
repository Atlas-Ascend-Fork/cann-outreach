/*!
 * \file logaddexp_infershape.cpp
 * \brief Logaddexp 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeLogaddexp(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* xShape = context->GetInputShape(0);
    const auto* yShape = context->GetInputShape(1);
    auto* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto rank = xShape->GetDimNum();
    if (rank < 1 || rank > 2 || yShape->GetDimNum() != rank) {
        return ge::GRAPH_FAILED;
    }
    for (size_t axis = 0; axis < rank; ++axis) {
        const auto xDim = xShape->GetDim(axis);
        if (xDim < -1 || xDim != yShape->GetDim(axis)) {
            return ge::GRAPH_FAILED;
        }
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Logaddexp).InferShape(InferShapeLogaddexp);

} // namespace ops
