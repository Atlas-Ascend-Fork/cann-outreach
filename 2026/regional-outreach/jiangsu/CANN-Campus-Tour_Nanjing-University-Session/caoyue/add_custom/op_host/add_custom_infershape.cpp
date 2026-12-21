/*!
 * \file add_custom_infershape.cpp
 * \brief add_custom 算子形状/数据类型推导
 *
 * 逐元素算子：输出 shape 与输入 x 完全一致（二维 [N2, N1]）；
 * 输出 dtype 与输入 dtype 一致（float16）。
 * 同时校验 x、y 两输入 shape 一致，不一致时返回失败。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeAddCustom(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* yShape = context->GetInputShape(1);
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr || xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 逐元素加法要求 x、y 形状一致
    if (xShape->GetDimNum() != yShape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->GetDimNum(); i++) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    *outputShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeAddCustom(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddCustom).InferShape(InferShapeAddCustom).InferDataType(InferDataTypeAddCustom);

} // namespace ops