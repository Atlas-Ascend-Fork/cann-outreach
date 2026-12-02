/*!
 * \file inplace_rsqrt_infershape.cpp
 * \brief InplaceRsqrt 的 Shape / DataType 推理
 *
 * 原位语义：输出与输入是同一块张量，因此输出 Shape、DataType 都直接取输入的值。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr size_t DIMS_LIMIT = 4;   // 4 维：[N4, N3, N2, N1]

/*!
 * \brief 推理输出 shape：与输入 self 完全一致（原位）
 */
static ge::graphStatus InferShapeInplaceRsqrt(gert::InferShapeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeInplaceRsqrt");

    const gert::Shape *selfShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShape);
    gert::Shape *outShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    OP_CHECK_IF(selfShape->GetDimNum() != DIMS_LIMIT,
                OP_LOGE(context, "InplaceRsqrt: input dim num = %zu, should be %zu",
                        selfShape->GetDimNum(), DIMS_LIMIT),
                return GRAPH_FAILED);

    outShape->SetDimNum(selfShape->GetDimNum());
    for (size_t i = 0; i < selfShape->GetDimNum(); ++i) {
        outShape->SetDim(i, selfShape->GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeInplaceRsqrt");
    return GRAPH_SUCCESS;
}

/*!
 * \brief 推理输出 dtype：与输入一致（仅支持 float16）
 */
static ge::graphStatus InferDataTypeInplaceRsqrt(gert::InferDataTypeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeInplaceRsqrt");

    ge::DataType selfDtype = context->GetInputDataType(IDX_0);
    OP_CHECK_IF(selfDtype != ge::DT_FLOAT16,
                OP_LOGE(context, "InplaceRsqrt: only support float16"), return GRAPH_FAILED);
    // 原位：输出 dtype 与输入相同
    context->SetOutputDataType(IDX_0, selfDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeInplaceRsqrt");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InplaceRsqrt)
    .InferShape(InferShapeInplaceRsqrt)
    .InferDataType(InferDataTypeInplaceRsqrt);

}  // namespace ops
