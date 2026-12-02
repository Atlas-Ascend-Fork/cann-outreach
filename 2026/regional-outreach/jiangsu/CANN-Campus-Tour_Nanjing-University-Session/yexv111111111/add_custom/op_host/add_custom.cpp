#include <algorithm>
#include <cstdint>
#include <limits>

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
namespace {
constexpr uint32_t CORE_LIMIT = 64;
constexpr uint32_t CORE_LIMIT_FALLBACK = 8;  // 平台信息不可用时的保守回退值.
constexpr uint32_t DMA_ALIGN_ELEMENTS = 16;  // 16 * sizeof(float16) == 32 bytes.
constexpr uint32_t TILE_LENGTH = 4096;

uint32_t QueryCoreLimit(gert::TilingContext* context)
{
    if (context == nullptr) {
        return CORE_LIMIT_FALLBACK;
    }
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return CORE_LIMIT_FALLBACK;
    }
    const uint64_t hwCores = platformInfo->GetCoreNumAic();
    if (hwCores == 0U) {
        return CORE_LIMIT_FALLBACK;
    }
    return hwCores < static_cast<uint64_t>(CORE_LIMIT)
               ? static_cast<uint32_t>(hwCores)
               : CORE_LIMIT;
}

ge::graphStatus CheckInputShapes(const gert::Shape& xShape,
                                 const gert::Shape& yShape)
{
    if (xShape.GetDimNum() != 2 || yShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
        if (xShape.GetDim(i) != yShape.GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    const int64_t totalLength = xShape.GetShapeSize();
    if (totalLength < 0 ||
        static_cast<uint64_t>(totalLength) >
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto* xStorageShape = context->GetInputShape(0);
    const auto* yStorageShape = context->GetInputShape(1);
    if (xStorageShape == nullptr || yStorageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& xShape = xStorageShape->GetStorageShape();
    const gert::Shape& yShape = yStorageShape->GetStorageShape();
    if (CheckInputShapes(xShape, yShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t totalLength =
        static_cast<uint32_t>(xShape.GetShapeSize());
    const uint64_t alignedBlockCount =
        (static_cast<uint64_t>(totalLength) + DMA_ALIGN_ELEMENTS - 1U) /
        DMA_ALIGN_ELEMENTS;

    const uint32_t coreLimit = QueryCoreLimit(context);
    uint32_t blockDim = 1U;
    if (alignedBlockCount > 0U) {
        blockDim = static_cast<uint32_t>(
            std::min<uint64_t>(coreLimit, alignedBlockCount));
    }

    uint64_t blockLength = 0U;
    if (alignedBlockCount > 0U) {
        const uint64_t blocksPerCore =
            (alignedBlockCount + blockDim - 1U) / blockDim;
        blockLength = blocksPerCore * DMA_ALIGN_ELEMENTS;
    }

    if (blockLength >
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return ge::GRAPH_FAILED;
    }

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(static_cast<uint32_t>(blockLength));
    tiling.set_tileLength(TILE_LENGTH);

    auto* rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());

    size_t* workspaceSize = context->GetWorkspaceSizes(1);
    if (workspaceSize == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSize[0] = 0U;
    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* yShape = context->GetInputShape(1);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->GetDimNum(); ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return GRAPH_FAILED;
        }
    }

    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, DT_FLOAT16);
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
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);

        // build.sh rewrites this value to the SoC passed through SOC_VERSION.
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);
}  // namespace ops
