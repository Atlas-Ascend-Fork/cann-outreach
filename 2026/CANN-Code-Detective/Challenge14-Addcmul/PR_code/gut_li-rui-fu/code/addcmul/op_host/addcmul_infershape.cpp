/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul 算子形状推导实现
 *
 * 输出 y 与三个输入同 shape；三输入 shape 必须完全一致（无广播），否则返回 GRAPH_FAILED。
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

static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("Addcmul", "infer shape failed: context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* inputShape = context->GetInputShape(0);
    const gert::Shape* x1Shape = context->GetInputShape(1);
    const gert::Shape* x2Shape = context->GetInputShape(2);
    if (inputShape == nullptr || x1Shape == nullptr || x2Shape == nullptr) {
        OP_LOGE(context, "Addcmul infer shape failed: input/x1/x2 shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!ShapeEqual(*inputShape, *x1Shape) || !ShapeEqual(*inputShape, *x2Shape)) {
        OP_LOGE(context, "Addcmul requires input/x1/x2 to share the same shape (no broadcast)");
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        OP_LOGE(context, "Addcmul infer shape failed: output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops
