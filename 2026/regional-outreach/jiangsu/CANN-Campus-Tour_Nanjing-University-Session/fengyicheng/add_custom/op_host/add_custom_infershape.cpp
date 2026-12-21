/**
 * @file add_custom_infershape.cpp
 * @brief add_custom 的输出 Shape 与数据类型推导。
 */
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeAddCustom(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDim(0) != yShape->GetDim(0) ||
        xShape->GetDim(1) != yShape->GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeAddCustom(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dataType = context->GetInputDataType(0);
    if (dataType != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, dataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddCustom)
    .InferShape(InferShapeAddCustom)
    .InferDataType(InferDataTypeAddCustom);

}  // namespace ops
