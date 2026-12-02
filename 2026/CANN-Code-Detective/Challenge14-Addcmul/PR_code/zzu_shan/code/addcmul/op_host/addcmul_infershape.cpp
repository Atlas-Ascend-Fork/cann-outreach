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
    // Addcmul 为逐元素三输入算子，输出形状与 input 完全一致
    const gert::Shape* input_shape = context->GetInputShape(0);
    gert::Shape* output_shape = context->GetOutputShape(0);
    if (input_shape == nullptr || output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *output_shape = *input_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops