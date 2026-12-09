/*!
 * \file softmax_infershape.cpp
 * \brief Softmax 算子形状推导实现（输出与输入同 shape）
 */

/*
 * 形状推导本身和逐元素算子（tanh/relu）完全一样：输出 shape = 输入 shape。
 * 区别不在 shape，而在“能否推导”：因为 softmax 有 dim 属性，理论上可以在
 * 推导阶段就校验 dim 是否越界（本例留给 tiling 阶段做），而逐元素算子
 * 的 shape 推导只做纯拷贝，没有任何需要额外检查的维度语义。
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeSoftmax(gert::InferShapeContext* context)
{
    for (size_t i = 0; i < 1; i++) {
        gert::Shape* output_shape = context->GetOutputShape(i);
        if (output_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const gert::Shape* in_shape = context->GetInputShape(i);
        if (in_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *output_shape = *in_shape;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Softmax).InferShape(InferShapeSoftmax);

} // namespace ops