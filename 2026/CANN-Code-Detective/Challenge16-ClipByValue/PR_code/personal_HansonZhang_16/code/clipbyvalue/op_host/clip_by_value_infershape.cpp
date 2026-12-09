/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导实现
 *
 * 三输入逐元素算子：y[i] = max(min(x[i], clip_value_max[i]), clip_value_min[i])
 * ⇒ 输出 y 与输入同 shape。以第 0 个输入 x 为基准，
 *    并校验 clip_value_min / clip_value_max 与 x 形状一致
 *    （逐元素三元运算要求三条输入同 shape，kernel 亦按同一偏移读取）。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 以第 0 个输入 x 的 shape 作为基准
    const gert::Shape* x_shape = context->GetInputShape(0);
    if (x_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // clip_value_min / clip_value_max 必须与 x 同 shape
    for (size_t i = 1; i < 3; i++) {
        const gert::Shape* other_shape = context->GetInputShape(i);
        if (other_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        if (other_shape->GetDimNum() != x_shape->GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t d = 0; d < x_shape->GetDimNum(); d++) {
            if (other_shape->GetDim(d) != x_shape->GetDim(d)) {
                return ge::GRAPH_FAILED;
            }
        }
    }

    // 输出 y 与输入 x 同 shape
    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *output_shape = *x_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops
