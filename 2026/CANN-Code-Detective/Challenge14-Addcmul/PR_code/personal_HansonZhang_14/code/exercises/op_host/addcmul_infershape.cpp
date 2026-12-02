/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul 算子形状推导实现
 *
 * 三输入逐元素算子：输出 y 与输入同 shape。
 * 以第 0 个输入 input 为基准，并校验 x1 / x2 与 input 形状一致
 * （逐元素三元运算要求三条输入同 shape）。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    // 以第 0 个输入 input 的 shape 作为基准
    const gert::Shape* input_shape = context->GetInputShape(0);
    if (input_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // x1 / x2 必须与 input 同 shape（逐元素三元运算）
    for (size_t i = 1; i < 3; i++) {
        const gert::Shape* other_shape = context->GetInputShape(i);
        if (other_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        if (other_shape->GetDimNum() != input_shape->GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t d = 0; d < input_shape->GetDimNum(); d++) {
            if (other_shape->GetDim(d) != input_shape->GetDim(d)) {
                return ge::GRAPH_FAILED;
            }
        }
    }

    // 输出 y 与输入同 shape
    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *output_shape = *input_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops
