/*!
 * \file gelu_infershape.cpp
 * \brief Gelu 算子形状推导实现
 *
 * Gelu 为单输入单输出、逐元素算子，输出 shape 与输入 shape 完全一致。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeGelu(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (inputShape == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Gelu).InferShape(InferShapeGelu);

} // namespace ops
