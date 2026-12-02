/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* input = context->GetInputShape(0);
    gert::Shape* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t inputIndex = 1; inputIndex < 3; ++inputIndex) {
        const gert::Shape* other = context->GetInputShape(inputIndex);
        if (other == nullptr || other->GetDimNum() != input->GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < input->GetDimNum(); ++dim) {
            if (input->GetDim(dim) >= 0 && other->GetDim(dim) >= 0 &&
                input->GetDim(dim) != other->GetDim(dim)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops
