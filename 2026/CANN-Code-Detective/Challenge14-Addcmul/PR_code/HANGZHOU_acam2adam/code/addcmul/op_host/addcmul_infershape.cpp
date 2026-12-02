#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

// Addcmul: y = input + value * x1 * x2
// 输入 input / x1 / x2 与输出 y 形状一致 (8, 2048)，ND，float32/float16/bfloat16。
// value 是标量属性，不占输入 shape。
static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 三路输入必须同时存在，输出形状以 input(第 0 路) 为准。
    const gert::Shape *inputShape = context->GetInputShape(0);
    const gert::Shape *x1Shape = context->GetInputShape(1);
    const gert::Shape *x2Shape = context->GetInputShape(2);
    if (inputShape == nullptr || x1Shape == nullptr || x2Shape == nullptr) {
        OP_LOGE(context, "Addcmul input shape pointer is nullptr");
        return ge::GRAPH_FAILED;
    }

    gert::Shape *outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        OP_LOGE(context, "Addcmul output shape pointer is nullptr");
        return ge::GRAPH_FAILED;
    }

    // 本算子不支持广播，x1/x2 必须与 input 同形，否则拒绝推导。
    if (*x1Shape != *inputShape || *x2Shape != *inputShape) {
        OP_LOGE(context, "Addcmul requires input/x1/x2 to have the same shape");
        return ge::GRAPH_FAILED;
    }

    // 形状推导：输出与基础输入 input 同形。
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

}  // namespace ops
