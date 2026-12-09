/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    // 逐元素比较算子，输出 shape 与输入 x1 一致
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

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
