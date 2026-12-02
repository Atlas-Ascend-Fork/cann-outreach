/*!
 * \file add_custom_infershape.cpp
 * \brief add_custom 算子形状推导实现：输出 shape = 输入 x 的 shape（逐元素运算）
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeAddCustom(gert::InferShapeContext* context)
{
    // 逐元素加法：输入 x、y shape 一致，输出 z 与 x 相同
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

IMPL_OP_INFERSHAPE(AddCustom).InferShape(InferShapeAddCustom);

} // namespace ops
