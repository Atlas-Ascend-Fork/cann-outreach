/*!
 * \file abs_infershape.cpp
 * \brief Abs 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeAbs(gert::InferShapeContext* context)
{
    // Abs 是单输入、单输出、逐元素算子，输出 shape 与输入一致
    const gert::Shape* input_shape = context->GetInputShape(0);
    gert::Shape* output_shape = context->GetOutputShape(0);
    if (input_shape == nullptr || output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *output_shape = *input_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Abs).InferShape(InferShapeAbs);

} // namespace ops
