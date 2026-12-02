/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    // LessEqual 为逐元素比较：y.shape == x1.shape == x2.shape
    const gert::Shape* x1_shape = context->GetInputShape(0);
    const gert::Shape* x2_shape = context->GetInputShape(1);
    gert::Shape*        y_shape = context->GetOutputShape(0);

    if (x1_shape == nullptr || x2_shape == nullptr || y_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输入 shape 必须一致（本题约束同 shape，无广播）
    if (*x1_shape != *x2_shape) {
        return ge::GRAPH_FAILED;
    }

    *y_shape = *x1_shape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLessEqual(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // LessEqual 输出恒为 bool，与输入 dtype 无关
    return context->SetOutputDataType(0, ge::DT_BOOL);
}


IMPL_OP_INFERSHAPE(LessEqual)
    .InferShape(InferShapeLessEqual)
    .InferDataType(InferDataTypeLessEqual);

} // namespace ops