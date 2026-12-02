#include <algorithm>
#include <cstdint>
#include <limits>

#include "add_custom_tiling.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"

namespace {

constexpr uint32_t kFloat16ElementsPerBlock = 32U / sizeof(uint16_t);
constexpr uint32_t kMaxTileLength = 8192U;

inline uint32_t CeilDiv(uint32_t value, uint32_t divisor)
{
    if (divisor == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(value) + divisor - 1U) / divisor);
}

inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return static_cast<uint32_t>(
        static_cast<uint64_t>(CeilDiv(value, alignment)) * alignment);
}

ge::graphStatus ValidateShapePair(const gert::Shape& xShape, const gert::Shape& yShape)
{
    // add_custom only accepts two-dimensional tensors of type [N2, N1].
    if (xShape.GetDimNum() != 2U || yShape.GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }
    if (xShape.GetDim(0U) != yShape.GetDim(0U) ||
        xShape.GetDim(1U) != yShape.GetDim(1U)) {
        return ge::GRAPH_FAILED;
    }
    if (xShape.GetDim(0U) < 0 || xShape.GetDim(1U) < 0) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr ||
        context->GetInputShape(0U) == nullptr ||
        context->GetInputShape(1U) == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& xShape = context->GetInputShape(0U)->GetOriginShape();
    const gert::Shape& yShape = context->GetInputShape(1U)->GetOriginShape();
    if (ValidateShapePair(xShape, yShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t shapeSize = xShape.GetShapeSize();
    if (shapeSize > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(shapeSize);

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0U) {
        coreNum = 1U;
    }

    // Every block starts on a 32-byte boundary, enabling aligned DataCopyPad.
    uint32_t blockDim = std::min(coreNum, CeilDiv(totalLength, kFloat16ElementsPerBlock));
    if (blockDim == 0U) {
        blockDim = 1U;
    }
    uint32_t blockLength = AlignUp(CeilDiv(totalLength, blockDim), kFloat16ElementsPerBlock);
    if (blockLength == 0U) {
        blockLength = kFloat16ElementsPerBlock;
    }
    const uint32_t tileLength = std::min(blockLength, kMaxTileLength);

    context->SetBlockDim(blockDim);

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileLength(tileLength);

    auto rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0U);
    const gert::Shape* yShape = context->GetInputShape(1U);
    gert::Shape* zShape = context->GetOutputShape(0U);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (ValidateShapePair(*xShape, *yShape) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto xDataType = context->GetInputDataType(0U);
    const auto yDataType = context->GetInputDataType(1U);
    if (xDataType != DT_FLOAT16 || yDataType != DT_FLOAT16) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0U, DT_FLOAT16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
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

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
