/*!
 * \file gelu_infershape.cpp
 * \brief Gelu 算子形状推导实现
 *
 * 单输入逐元素激活（tanh 近似）：输出 shape 与输入 x 完全一致，
 * 不存在广播与第二输入，无需一致性校验。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeGelu(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    *outputShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Gelu).InferShape(InferShapeGelu);

} // namespace ops
