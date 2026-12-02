#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "relu_tiling.h"

namespace {
constexpr uint32_t kTileElements = 4096;

ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto *x = ctx->GetInputShape(0);
    auto *y = ctx->GetOutputShape(0);
    if (!x || !y || x->GetDimNum() != 4) return ge::GRAPH_FAILED;
    *y = *x;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ctx->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *ctx) {
    const auto *x = ctx->GetInputShape(0);
    if (!x || x->GetOriginShape().GetDimNum() != 4) return ge::GRAPH_FAILED;
    const int64_t count = x->GetStorageShape().GetShapeSize();
    if (count < 0) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    if (cores == 0) return ge::GRAPH_FAILED;
    const uint64_t tiles = (static_cast<uint64_t>(count) + kTileElements - 1) / kTileElements;
    ctx->SetBlockDim(tiles == 0 ? 1 : std::min<uint64_t>(cores, tiles));
    optiling::ReluTilingData data;
    data.set_elements(count);
    data.set_tileElements(kTileElements);
    auto *raw = ctx->GetRawTilingData();
    if (!raw || raw->GetCapacity() < data.GetDataSize()) return ge::GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class Relu : public OpDef {
public:
    explicit Relu(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(InferShape);
        this->SetInferDataType(InferType);
        this->AICore().SetTiling(Tile);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Relu);
}
