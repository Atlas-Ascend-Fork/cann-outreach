#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* input = context->GetInputShape(0);
    const auto* lower = context->GetInputShape(1);
    const auto* upper = context->GetInputShape(2);
    auto* output = context->GetOutputShape(0);
    if (input == nullptr || lower == nullptr || upper == nullptr || output == nullptr ||
        *input != *lower || *input != *upper) {
        return ge::GRAPH_FAILED;
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops
