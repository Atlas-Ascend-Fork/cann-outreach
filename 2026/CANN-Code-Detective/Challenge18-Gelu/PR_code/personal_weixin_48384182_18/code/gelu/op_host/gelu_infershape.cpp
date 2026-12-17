/*!
 * \file gelu_infershape.cpp
 * \brief Gelu 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeGelu(gert::InferShapeContext* context)
{
    // TODO: 实现形状推导逻辑
    const gert::Shape* input_shape = context->GetInputShape(0);
    // 注意：无输入算子时 input_shape 为 nullptr，需在此处手动设置输出 shape
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape);

    gert::Shape* output_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);
    *output_shape = *input_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Gelu).InferShape(InferShapeGelu);

} // namespace ops
