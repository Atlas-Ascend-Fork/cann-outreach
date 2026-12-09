/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "../op_kernel/clip_by_value_tiling_data.h"

namespace ops {

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t index = 0; index < 3; ++index) {
        const auto* shape = context->GetInputShape(index);
        if (shape == nullptr || shape->GetDimNum() != 2 ||
            shape->GetDim(0) != CLIP_BY_VALUE_ROWS || shape->GetDim(1) != CLIP_BY_VALUE_COLUMNS) {
            return ge::GRAPH_FAILED;
        }
    }
    auto* output = context->GetOutputShape(0);
    if (output == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *output = *context->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops
