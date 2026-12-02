#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include <limits>

namespace {
ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto &x = *ctx->GetInputShape(0);
    const auto &y = *ctx->GetInputShape(1);
    if (x.GetDimNum() != 2 || y.GetDimNum() != 2) return ge::GRAPH_FAILED;
    auto &z = *ctx->GetOutputShape(0);
    z = x;
    for (size_t i = 0; i < 2; ++i) {
        const auto a = x.GetDim(i), b = y.GetDim(i);
        if (a >= 0 && b >= 0 && a != b) return ge::GRAPH_FAILED;
        if (a < 0) z.SetDim(i, b);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *ctx) {
    const auto &x = ctx->GetInputShape(0)->GetStorageShape();
    const auto &y = ctx->GetInputShape(1)->GetStorageShape();
    if (x.GetDimNum() != 2 || y.GetDimNum() != 2) return ge::GRAPH_FAILED;
    uint64_t elements = 1;
    for (size_t i = 0; i < 2; ++i) {
        auto dim = x.GetDim(i);
        if (dim < 0 || dim != y.GetDim(i)) return ge::GRAPH_FAILED;
        auto n = static_cast<uint64_t>(dim);
        if (n && elements > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / n)
            return ge::GRAPH_FAILED;
        elements *= n;
    }
    optiling::AddCustomTilingData data;
    data.set_elements(elements);
    auto *raw = ctx->GetRawTilingData();
    if (raw->GetCapacity() < data.GetDataSize()) return ge::GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType([](gert::InferDataTypeContext *ctx) {
            ctx->SetOutputDataType(0, ge::DT_FLOAT16);
            return ge::GRAPH_SUCCESS;
        });
        this->AICore().SetTiling(Tile).AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
}  // namespace ops
