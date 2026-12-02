#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }

    // 使用 8 个 AI Core 并行处理
    context->SetBlockDim(8);

    tiling.set_totalLength(totalLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetSize());
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graph::Status InferShape(const shape_infer::InferenceContext *context,
                                shape_infer::InferredShape &inferredShape)
{
    // z 与 x 同形状（x、y、z 均为 [N2, N1] 的 2 维张量）
    inferredShape.SetOutputShape(0, context->GetInputShape(0));
    return GRAPH_SUCCESS;
}

static graph::Status InferDataType(const shape_infer::InferenceContext *context,
                                   shape_infer::InferredShape &inferredShape)
{
    inferredShape.SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend310p");
    }
};

OP_ADD(AddCustom);
} // namespace ops
