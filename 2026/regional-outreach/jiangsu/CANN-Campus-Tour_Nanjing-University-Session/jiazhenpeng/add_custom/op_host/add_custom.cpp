#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "add_custom_tiling.h"

namespace {
constexpr uint32_t kTile = 4096;

bool Matching2D(const gert::Shape &x, const gert::Shape &y)
{
    if (x.GetDimNum() != 2 || y.GetDimNum() != 2) return false;
    for (size_t i = 0; i < 2; ++i) {
        if (x.GetDim(i) >= 0 && y.GetDim(i) >= 0 && x.GetDim(i) != y.GetDim(i)) {
            return false;
        }
    }
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext *ctx)
{
    auto x = ctx->GetInputShape(0);
    auto y = ctx->GetInputShape(1);
    auto z = ctx->GetOutputShape(0);
    if (!x || !y || !z || !Matching2D(*x, *y)) return ge::GRAPH_FAILED;
    *z = *x;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext *ctx)
{
    if (ctx->GetInputDataType(0) != ge::DT_FLOAT16 ||
        ctx->GetInputDataType(1) != ge::DT_FLOAT16) return ge::GRAPH_FAILED;
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *ctx)
{
    const auto *a = ctx->GetInputShape(0);
    const auto *b = ctx->GetInputShape(1);
    if (!a || !b || !ctx->GetPlatformInfo()) return ge::GRAPH_FAILED;
    const auto &x = a->GetStorageShape();
    const auto &y = b->GetStorageShape();
    if (!Matching2D(x, y)) return ge::GRAPH_FAILED;
    const int64_t rows = x.GetDim(0), cols = x.GetDim(1);
    if (rows <= 0 || cols <= 0 || y.GetDim(0) != rows || y.GetDim(1) != cols ||
        rows > UINT32_MAX / cols) return ge::GRAPH_FAILED;

    const auto total = static_cast<uint32_t>(rows * cols);
    const uint32_t tiles = 1 + (total - 1) / kTile;
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    auto workspace = ctx->GetWorkspaceSizes(1);
    auto raw = ctx->GetRawTilingData();
    if (!cores || !workspace || !raw) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    ctx->SetBlockDim(std::min(cores, tiles));
    AddCustomTilingData data;
    data.set_total(total);
    data.set_tileSize(kTile);
    if (raw->GetCapacity() < data.GetDataSize()) return ge::GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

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
        this->SetInferShape(::InferShape).SetInferDataType(::InferType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
}  // namespace ops