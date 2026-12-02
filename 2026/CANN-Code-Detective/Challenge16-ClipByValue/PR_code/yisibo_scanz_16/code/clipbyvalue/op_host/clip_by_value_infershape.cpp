/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导实现
 *
 * 题目约束三输入同 shape（y = max(min(x, clip_value_max), clip_value_min) 逐元素）。
 * kernel 按扁平一维索引直读三输入 GM，不支持广播——广播输入会让 clip 值按输出
 * 形状索引而 GM 越界读。故 infershape 阶段强制校验 clip_value_min/clip_value_max
 * 与 x 逐维一致，不一致返回 GRAPH_FAILED 拒绝该图。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* minShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, minShape);
    const gert::Shape* maxShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxShape);

    OP_CHECK_IF(*minShape != *xShape,
        OP_LOGE(context, "clip_value_min shape must be identical to x, broadcast unsupported"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(*maxShape != *xShape,
        OP_LOGE(context, "clip_value_max shape must be identical to x, broadcast unsupported"),
        return ge::GRAPH_FAILED);

    gert::Shape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    *outputShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops
