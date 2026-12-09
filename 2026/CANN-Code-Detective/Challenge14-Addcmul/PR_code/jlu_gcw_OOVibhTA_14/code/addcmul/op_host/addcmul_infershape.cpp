/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (!input || !output) return ge::GRAPH_FAILED;
    for (size_t i = 1; i < 3; ++i) {
        const auto* other = context->GetInputShape(i);
        if (!other || other->GetDimNum() != input->GetDimNum()) return ge::GRAPH_FAILED;
        for (size_t j = 0; j < input->GetDimNum(); ++j) {
            if (input->GetDim(j) >= 0 && other->GetDim(j) >= 0 && input->GetDim(j) != other->GetDim(j)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops
