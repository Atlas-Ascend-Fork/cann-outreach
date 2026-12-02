/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    const gert::Shape* x1Shape = context->GetInputShape(0);
    const gert::Shape* x2Shape = context->GetInputShape(1);
    if (x1Shape == nullptr || x2Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 逐元素比较要求 x1/x2 形状完全一致，否则 kernel 按 x1 长度读 x2 会越界
    if (x1Shape->GetDimNum() != x2Shape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < x1Shape->GetDimNum(); ++i) {
        if (x1Shape->GetDim(i) != x2Shape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *x1Shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
