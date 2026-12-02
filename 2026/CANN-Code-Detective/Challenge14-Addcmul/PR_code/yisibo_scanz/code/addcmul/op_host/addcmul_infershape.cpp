/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul 算子形状推导实现
 *
 * 题目约束三输入同 shape（y = input + value * x1 * x2 逐元素）。kernel 按扁平
 * 一维索引直读三输入 GM，不支持广播——广播输入会让 x1/x2 按输出形状索引而
 * GM 越界读。故 infershape 阶段强制校验 x1/x2 与 input 逐维一致，不一致返回
 * GRAPH_FAILED 拒绝该图。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape* x1Shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    const gert::Shape* x2Shape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);

    OP_CHECK_IF(*x1Shape != *inputShape,
        OP_LOGE(context, "x1 shape must be identical to input, broadcast unsupported"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(*x2Shape != *inputShape,
        OP_LOGE(context, "x2 shape must be identical to input, broadcast unsupported"),
        return ge::GRAPH_FAILED);

    gert::Shape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops
