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
    // 三输入必须同形状：kernel 用同一个 totalNum 为四个 GlobalTensor 设置
    // buffer 长度，并以此发起等长 DataCopyPad，形状不一致会越界访问 GM。
    const gert::Shape* input_shape = context->GetInputShape(0);
    const gert::Shape* x1_shape = context->GetInputShape(1);
    const gert::Shape* x2_shape = context->GetInputShape(2);
    if (input_shape == nullptr || x1_shape == nullptr || x2_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (*input_shape != *x1_shape || *input_shape != *x2_shape) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 逐元素算子：输出形状与输入一致
    *output_shape = *input_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops
