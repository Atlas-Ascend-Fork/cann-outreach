/*!
 * \file silu_infershape.cpp
 * \brief Silu 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeSilu(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    if (x == nullptr || y == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *y = *x;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Silu).InferShape(InferShapeSilu);

} // namespace ops
