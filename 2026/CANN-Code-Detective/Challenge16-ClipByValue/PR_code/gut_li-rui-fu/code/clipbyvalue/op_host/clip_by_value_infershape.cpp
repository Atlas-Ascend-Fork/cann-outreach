/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    // y 的 shape 与 x 完全一致
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    *yShape = *xShape;

    // clip_value_min / clip_value_max 需与 x 同 shape（或可广播为同 shape），此处仅做维度一致性校验
    for (size_t i = 1; i < 3; ++i) {
        const gert::Shape* boundShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, boundShape);
        OP_CHECK_IF(
            boundShape->GetDimNum() != xShape->GetDimNum(),
            OP_LOGE(context, "input %zu dim num %zu is not equal to x dim num %zu", i, boundShape->GetDimNum(),
                    xShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops
