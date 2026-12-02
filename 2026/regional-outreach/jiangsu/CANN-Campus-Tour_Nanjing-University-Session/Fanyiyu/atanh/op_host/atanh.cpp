#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "atanh_tiling.h"

namespace optiling {
constexpr uint32_t kTileLength = 128;
constexpr uint32_t kTmpBufferBytes = 64 * 1024;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *shape = context->GetInputShape(0);
    if (shape == nullptr || shape->GetOriginShape().GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t totalLength = static_cast<uint64_t>(shape->GetOriginShape().GetShapeSize());
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint32_t coreCount = platform.GetCoreNumAiv();
    if (coreCount == 0) {
        coreCount = 1;
    }
    const uint64_t blocksNeeded = (totalLength + kTileLength - 1) / kTileLength;
    const uint32_t blockDim = static_cast<uint32_t>(blocksNeeded < coreCount ? blocksNeeded : coreCount);
    context->SetBlockDim(blockDim);

    context->SetTilingDataSize(sizeof(AtanhTilingData));
    AtanhTilingData *tiling = context->GetTilingData<AtanhTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = totalLength;
    tiling->tileLength = kTileLength;
    tiling->tmpBufferBytes = kTmpBufferBytes;
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *input = context->GetInputShape(0);
    if (input == nullptr || input->GetDimNum() != 4) {
        return GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = *input;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(Atanh);
}  // namespace ops
