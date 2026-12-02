#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstddef>
#include <limits>

namespace {

constexpr size_t kRank = 2;
constexpr uint64_t kMaxBlocks = 8;
constexpr int64_t kUnknownDim = -1;

ge::graphStatus InferAddCustomShape(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* y = context->GetInputShape(1);
    auto* z = context->GetOutputShape(0);
    if (x == nullptr || y == nullptr || z == nullptr ||
        x->GetDimNum() != kRank || y->GetDimNum() != kRank) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape output = *x;
    for (size_t axis = 0; axis < kRank; ++axis) {
        const auto xDim = x->GetDim(axis);
        const auto yDim = y->GetDim(axis);
        if (xDim < kUnknownDim || yDim < kUnknownDim ||
            (xDim >= 0 && yDim >= 0 && xDim != yDim)) {
            return ge::GRAPH_FAILED;
        }
        if (xDim == kUnknownDim) {
            output.SetDim(axis, yDim);
        }
    }
    *z = output;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferAddCustomDataType(gert::InferDataTypeContext* context)
{
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 ||
        context->GetInputDataType(1) != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileAddCustom(gert::TilingContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* y = context->GetInputShape(1);
    if (x == nullptr || y == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = x->GetStorageShape();
    const auto& yShape = y->GetStorageShape();
    if (xShape.GetDimNum() != kRank || yShape.GetDimNum() != kRank) {
        return ge::GRAPH_FAILED;
    }

    const int64_t n2 = xShape.GetDim(0);
    const int64_t n1 = xShape.GetDim(1);
    if (n2 < 0 || n1 < 0 || n2 != yShape.GetDim(0) || n1 != yShape.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    constexpr auto kMaxElements = std::numeric_limits<int64_t>::max() / sizeof(uint16_t);
    if (n1 != 0 && static_cast<uint64_t>(n2) > kMaxElements / static_cast<uint64_t>(n1)) {
        return ge::GRAPH_FAILED;
    }

    auto* tiling = context->GetTilingData<AddCustomTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t length = static_cast<uint64_t>(n2) * static_cast<uint64_t>(n1);
    const uint64_t tiles = (length + kTileElements - 1) / kTileElements;
    tiling->length = length;
    context->SetBlockDim(static_cast<uint32_t>(std::max<uint64_t>(1, std::min(tiles, kMaxBlocks))));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(InferAddCustomShape).SetInferDataType(InferAddCustomDataType);
        AICore().SetTiling(TileAddCustom).AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
