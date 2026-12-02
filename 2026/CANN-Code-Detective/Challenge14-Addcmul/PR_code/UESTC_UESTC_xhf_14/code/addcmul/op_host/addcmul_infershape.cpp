#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    if (context == nullptr) { return ge::GRAPH_FAILED; }
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr) { return ge::GRAPH_FAILED; }
    for (size_t i = 1; i < 3; ++i) {
        const auto* other = context->GetInputShape(i);
        if (other == nullptr || other->GetDimNum() != input->GetDimNum()) { return ge::GRAPH_FAILED; }
        for (size_t d = 0; d < input->GetDimNum(); ++d) {
            if (input->GetDim(d) >= 0 && other->GetDim(d) >= 0 && input->GetDim(d) != other->GetDim(d)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);
}
