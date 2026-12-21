#include "register/op_def_registry.h"
#include "leaky_relu_custom_tiling.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *ctx) {
    const auto &s = ctx->GetInputShape(0)->GetStorageShape();
    if (s.GetDimNum() != 3 || s.GetDim(0) != 8 || s.GetDim(1) != 200 ||
        s.GetDim(2) != 1024 || ctx->GetInputShape(1)->GetStorageShape().GetShapeSize() != 1)
        return ge::GRAPH_FAILED;
    ctx->SetBlockDim(8);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    LeakyReluCustomTilingData data;
    data.set_length(8 * 200 * 1024);
    auto raw = ctx->GetRawTilingData();
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    *ctx->GetOutputShape(0) = *ctx->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ctx->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
class LeakyReluCustom : public OpDef {
public:
    explicit LeakyReluCustom(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("a").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(LeakyReluCustom);
}
