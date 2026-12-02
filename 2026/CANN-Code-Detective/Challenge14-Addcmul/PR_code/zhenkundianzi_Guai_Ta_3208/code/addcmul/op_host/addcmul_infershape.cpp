/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 三路输入 shape
    const gert::Shape* inputShape = context->GetInputShape(0);
    const gert::Shape* x1Shape    = context->GetInputShape(1);
    const gert::Shape* x2Shape    = context->GetInputShape(2);
    if (inputShape == nullptr || x1Shape == nullptr || x2Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 本算子不支持广播，三路输入形状必须完全一致
    if (*inputShape != *x1Shape || *inputShape != *x2Shape) {
        return ge::GRAPH_FAILED;
    }

    // 输出 y 与 input 形状一致
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *inputShape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops