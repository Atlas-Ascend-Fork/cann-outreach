#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // The challenge specifies equal shapes, without broadcasting.
    for (size_t index = 1; index < 3; ++index) {
        const auto* other = context->GetInputShape(index);
        if (other == nullptr || other->GetDimNum() != input->GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < input->GetDimNum(); ++dim) {
            if (other->GetDim(dim) != input->GetDim(dim)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);
} // namespace ops
