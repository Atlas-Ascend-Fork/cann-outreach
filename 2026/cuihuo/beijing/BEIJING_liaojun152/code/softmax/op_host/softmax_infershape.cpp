/*!
 * \file softmax_infershape.cpp
 * \brief Softmax 算子形状推导实现
 *
 * Softmax 不改变张量形状：输出与输入 shape 完全一致（支持 1~5 维及任意 dim）。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeSoftmax(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* inShape = context->GetInputShape(0);
    gert::Shape* outShape = context->GetOutputShape(0);
    if (inShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outShape = *inShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Softmax).InferShape(InferShapeSoftmax);

} // namespace ops
