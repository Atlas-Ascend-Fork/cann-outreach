#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* ctx)
{
    auto x = ctx->GetInputShape(0);
    auto y = ctx->GetOutputShape(0);
    if (!x || !y) return ge::GRAPH_FAILED;
    for (size_t i = 1; i < 3; ++i) {
        auto bounds = ctx->GetInputShape(i);
        if (!bounds || !(*bounds == *x)) return ge::GRAPH_FAILED;
    }
    *y = *x;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);
}
