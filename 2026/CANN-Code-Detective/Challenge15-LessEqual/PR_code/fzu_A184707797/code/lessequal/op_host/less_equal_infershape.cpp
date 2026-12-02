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
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    if (!a || !b || a->GetDimNum() != 2 || b->GetDimNum() != 2 ||
        a->GetDim(0) != 8 || a->GetDim(1) != 2048 ||
        b->GetDim(0) != 8 || b->GetDim(1) != 2048) return ge::GRAPH_FAILED;
    const gert::Shape* input_shape = a;
    // 注意：无输入算子时 input_shape 为 nullptr，需在此处手动设置输出 shape

    for (size_t i = 0; i < 1; i++) {
        gert::Shape* output_shape = context->GetOutputShape(i);
        if (output_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const gert::Shape* in_shape = (i < 1) ? context->GetInputShape(i) : input_shape;
        if (in_shape == nullptr) {
            in_shape = input_shape;
        }
        if (in_shape != nullptr) {
            *output_shape = *in_shape;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLessEqual(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto dtype = context->GetInputDataType(0);
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) ||
        context->GetInputDataType(1) != dtype) return ge::GRAPH_FAILED;
    return context->SetOutputDataType(0, ge::DT_BOOL);
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual).InferDataType(InferDataTypeLessEqual);

} // namespace ops
