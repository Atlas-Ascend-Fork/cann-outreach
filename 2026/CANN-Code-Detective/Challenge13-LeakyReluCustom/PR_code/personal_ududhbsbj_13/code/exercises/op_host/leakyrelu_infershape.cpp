/*!
 * \file leakyrelu_infershape.cpp
 * \brief 形状推导：y.shape == x.shape；对空输入/空输出显式报错，不静默成功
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
    const gert::Shape* inShape = context->GetInputShape(0);
    if (inShape == nullptr || inShape->GetDimNum() == 0) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outShape = context->GetOutputShape(0);
    if (outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outShape = *inShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Leakyrelu).InferShape(InferShapeLeakyrelu);

} // namespace ops
