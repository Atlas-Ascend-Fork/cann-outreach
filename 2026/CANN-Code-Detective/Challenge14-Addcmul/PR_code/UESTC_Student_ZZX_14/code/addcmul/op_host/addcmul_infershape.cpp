/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul shape inference for three equal-shaped inputs.
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 1; i < 3; ++i) {
        const auto* other = context->GetInputShape(i);
        if (other == nullptr || *other != *input) {
            return ge::GRAPH_FAILED;
        }
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);
} // namespace ops
