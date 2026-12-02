/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导实现
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* minShape = context->GetInputShape(1);
    const gert::Shape* maxShape = context->GetInputShape(2);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || minShape == nullptr || maxShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 本题采用三个同形状 Tensor 输入，不涉及广播。
    if (xShape->GetDimNum() != minShape->GetDimNum() ||
        xShape->GetDimNum() != maxShape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->GetDimNum(); ++i) {
        if (xShape->GetDim(i) != minShape->GetDim(i) ||
            xShape->GetDim(i) != maxShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);
} // namespace ops
