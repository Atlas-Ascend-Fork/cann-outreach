#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *ctx)
{
    const auto &x = ctx->GetInputShape(0)->GetStorageShape();
    const auto &y = ctx->GetInputShape(1)->GetStorageShape();
    if (x.GetDimNum() != 2 || y.GetDimNum() != 2 ||
        x.GetDim(0) != y.GetDim(0) || x.GetDim(1) != y.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    const auto rows = x.GetDim(0);
    const auto cols = x.GetDim(1);
    if (rows <= 0 || cols <= 0 || rows > UINT32_MAX / cols) {
        return ge::GRAPH_FAILED;
    }
    AddCustomTilingData data;
    data.set_totalLength(static_cast<uint32_t>(rows * cols));
    auto *raw = ctx->GetRawTilingData();
    if (!raw || raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *ctx)
{
    const auto *x = ctx->GetInputShape(0);
    const auto *y = ctx->GetInputShape(1);
    if (x->GetDimNum() != 2 || y->GetDimNum() != 2) return GRAPH_FAILED;
    for (size_t i = 0; i < 2; ++i) {
        if (x->GetDim(i) >= 0 && y->GetDim(i) >= 0 &&
            x->GetDim(i) != y->GetDim(i)) return GRAPH_FAILED;
    }
    *ctx->GetOutputShape(0) = *x;
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext *ctx)
{
    ctx->SetOutputDataType(0, ctx->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
}
