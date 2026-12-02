#include "atanh_tiling.h"
#include "register/op_def_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {

// ---------------- InferShape: 输出与输入同 shape 同 dtype ----------------
static ge::graphStatus AtanhInferShape(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    gert::Shape *outputShape = context->GetOutputShape(0);
    OPS_LOG_E_IF_NULL(context, inputShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, outputShape, return ge::GRAPH_FAILED);
    *outputShape = *inputShape;  // 4维 [N4, N3, N2, N1] 原样输出
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AtanhInferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));  // float16
    return ge::GRAPH_SUCCESS;
}

// ---------------- Tiling: 拆分循环处理 ----------------
static ge::graphStatus AtanhTilingFunc(gert::TilingContext *context)
{
    auto shape = context->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, shape);

    uint32_t totalLength = 1;
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(shape->GetDim(i));
    }

    optiling::AtanhTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(totalLength);  // 单卡数据一次算完；数据过大时可按硬件 ubSize 分块

    context->SetBlockDim(1);
    context->SetTilingKey(0);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetSize());
    return ge::GRAPH_SUCCESS;
}

// ---------------- 算子注册 ----------------
IMPL_OP(Atanh)
    .ParaType()
    .Input("x")
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .ValueDepend()
    .Output("y")
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
    .InferShape(AtanhInferShape)
    .InferDataType(AtanhInferDataType)
    .Tiling(AtanhTilingFunc);

}  // namespace ops
