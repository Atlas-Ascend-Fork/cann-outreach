#include <algorithm>
#include <cstddef>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "relu_tiling.h"

namespace {
constexpr std::size_t kRank = 4;

bool IsConcrete4D(const gert::Shape& shape)
{
    if (shape.GetDimNum() != kRank) {
        return false;
    }
    for (std::size_t axis = 0; axis < kRank; ++axis) {
        if (shape.GetDim(axis) < 0) {
            return false;
        }
    }
    return true;
}

bool GetElementCount(const gert::Shape& shape, uint64_t& count)
{
    if (!IsConcrete4D(shape)) {
        return false;
    }
    for (std::size_t axis = 0; axis < kRank; ++axis) {
        if (shape.GetDim(axis) == 0) {
            count = 0;
            return true;
        }
    }

    // Keep the element count and the FP16 byte size representable in int64_t.
    constexpr uint64_t kMaxElements = std::numeric_limits<int64_t>::max() / relu_config::kElementBytes;
    count = 1;
    for (std::size_t axis = 0; axis < kRank; ++axis) {
        const auto dim = static_cast<uint64_t>(shape.GetDim(axis));
        if (count > kMaxElements / dim) {
            return false;
        }
        count *= dim;
    }
    return true;
}

ge::graphStatus InferReluShape(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr || !IsConcrete4D(*input)) {
        return ge::GRAPH_FAILED;
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferReluDataType(gert::InferDataTypeContext* context)
{
    if (context->GetInputDataType(0) != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileRelu(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    uint64_t elements = 0;
    if (input == nullptr || !GetElementCount(input->GetStorageShape(), elements)) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t tiles = (elements + relu_config::kTileElements - 1) / relu_config::kTileElements;
    uint32_t blocks = 1;  // The empty tensor uses one block, which returns immediately.
    if (tiles > 0) {
        auto* platformInfo = context->GetPlatformInfo();
        if (platformInfo == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const platform_ascendc::PlatformAscendC platform(platformInfo);
        blocks = static_cast<uint32_t>(std::min<uint64_t>(tiles, platform.GetCoreNumAiv()));
        if (blocks == 0) {
            return ge::GRAPH_FAILED;
        }
    }

    auto* tiling = context->GetTilingData<ReluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    tiling->elementCount = elements;
    tiling->tilesPerCore = tiles / blocks;
    tiling->coresWithExtraTile = tiles % blocks;
    workspace[0] = 0;
    context->SetBlockDim(blocks);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace ops {
class Relu : public OpDef {
public:
    explicit Relu(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(InferReluShape).SetInferDataType(InferReluDataType);
        this->AICore().SetTiling(TileRelu).AddConfig("ascend910b");
    }
};

OP_ADD(Relu);
}  // namespace ops
