/*!
 * \file leakyrelu_infershape.cpp
 * \brief Leakyrelu 算子形状推导实现
 *
 * 逐元素算子：输出 y 与输入 x 同形状，形状推导直接继承第 0 个输入的形状。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLeakyrelu(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Leakyrelu).InferShape(InferShapeLeakyrelu);

} // namespace ops
