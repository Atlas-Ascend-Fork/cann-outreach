/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

// 判断两个 shape 是否完全一致（本算子不支持广播）
static bool IsSameShape(const gert::Shape* a, const gert::Shape* b)
{
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a->GetDimNum() != b->GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < a->GetDimNum(); i++) {
        if (a->GetDim(i) != b->GetDim(i)) {
            return false;
        }
    }
    return true;
}

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    // 三输入逐元素裁剪算子：输出 shape 与输入 x 的 shape 完全一致
    const gert::Shape* x_shape = context->GetInputShape(0);
    const gert::Shape* clip_value_min_shape = context->GetInputShape(1);
    const gert::Shape* clip_value_max_shape = context->GetInputShape(2);
    if (x_shape == nullptr || clip_value_min_shape == nullptr || clip_value_max_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 本算子不支持广播：三输入必须同形状，否则 kernel 按 totalNum 读取会越界
    if (!IsSameShape(x_shape, clip_value_min_shape) || !IsSameShape(x_shape, clip_value_max_shape)) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* y_shape = context->GetOutputShape(0);
    if (y_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *y_shape = *x_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops
