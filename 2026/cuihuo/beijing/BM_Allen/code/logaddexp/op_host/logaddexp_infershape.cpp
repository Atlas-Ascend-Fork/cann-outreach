/*!
 * \file logaddexp_infershape.cpp
 * \brief Logaddexp 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLogaddexp(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* yShape = context->GetInputShape(1);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (xShape->GetDimNum() != yShape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->GetDimNum(); ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Logaddexp).InferShape(InferShapeLogaddexp);

} // namespace ops
