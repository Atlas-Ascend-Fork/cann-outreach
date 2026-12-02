/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 *
 * 输出 y 与 x1 同 shape（dtype 由 OpDef 声明为 DT_BOOL，不在 infershape 中修改）；
 * x1/x2 shape 必须完全一致（无广播），否则返回 GRAPH_FAILED。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static bool ShapeEqual(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("LessEqual", "infer shape failed: context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* x1Shape = context->GetInputShape(0);
    const gert::Shape* x2Shape = context->GetInputShape(1);
    if (x1Shape == nullptr || x2Shape == nullptr) {
        OP_LOGE(context, "LessEqual infer shape failed: x1/x2 shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!ShapeEqual(*x1Shape, *x2Shape)) {
        OP_LOGE(context, "LessEqual requires x1/x2 to share the same shape (no broadcast)");
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        OP_LOGE(context, "LessEqual infer shape failed: output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    *outputShape = *x1Shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
