#include "../op_kernel/relu_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr || input->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileRelu(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    if (input == nullptr || input->GetOriginShape().GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    const int64_t count = input->GetStorageShape().GetShapeSize();
    if (count < 0 || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto* tiling = context->GetTilingData<ReluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t vectorCores = platform.GetCoreNumAiv();
    if (tiling == nullptr || workspace == nullptr || vectorCores == 0) {
        return ge::GRAPH_FAILED;
    }

    tiling->elementCount = static_cast<uint64_t>(count);
    workspace[0] = 0;
    const uint64_t tileCount = count == 0 ? 1 : 1 + (tiling->elementCount - 1) / kReluTileElements;
    const uint32_t blocks = tileCount < vectorCores ? static_cast<uint32_t>(tileCount) : vectorCores;
    return context->SetBlockDim(blocks);
}

}  // namespace

namespace ops {

class Relu : public OpDef {
public:
    explicit Relu(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        this->AICore().SetTiling(TileRelu).AddConfig("ascend910b");
    }
};

OP_ADD(Relu);

}  // namespace ops
