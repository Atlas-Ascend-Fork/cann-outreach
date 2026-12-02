/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 *
 * 逐元素比较：y 与 x1 / x2 同 shape（x1、x2 由 op_def 的 AutoContiguous 保证一致，
 * 广播不在本期范围内）⇒ 输出 shape 直接取第 0 个输入的 shape。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    const gert::Shape* x1Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    *yShape = *x1Shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
