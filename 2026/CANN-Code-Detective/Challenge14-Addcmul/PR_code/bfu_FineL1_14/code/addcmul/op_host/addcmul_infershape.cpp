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
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (inputShape == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 本题不涉及 broadcasting，三个输入必须具有完全相同的形状。
    for (size_t inputIndex = 1; inputIndex < 3; ++inputIndex) {
        const gert::Shape* otherShape = context->GetInputShape(inputIndex);
        if (otherShape == nullptr || otherShape->GetDimNum() != inputShape->GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < inputShape->GetDimNum(); ++dim) {
            if (otherShape->GetDim(dim) != inputShape->GetDim(dim)) {
                return ge::GRAPH_FAILED;
            }
        }
    }

    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops
