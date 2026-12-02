/**
 * @file add_custom.cpp
 * @brief Host-side operator definition, shape/type inference and tiling for
 *        add_custom: z = x + y.
 */

#include "add_custom_tiling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr uint32_t kBufferNum = 2U;                 // Double buffering.
constexpr uint32_t kElementBytes = 2U;              // sizeof(float16).
constexpr uint32_t kAlignElements = 32U / kElementBytes;  // 32-byte alignment.
constexpr uint32_t kReservedUbBytes = 2048U;        // Leave room for runtime use.
constexpr uint32_t kTilesPerBlock = 8U;             // Target tiles per AI Core.
constexpr uint32_t kMinElementsPerCore = 2048U;     // Avoid spreading tiny tensors.

uint32_t AlignDown(uint32_t value, uint32_t alignment)
{
    return (value / alignment) * alignment;
}

uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return ((value + alignment - 1U) / alignment) * alignment;
}

bool IsSameShape(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0U; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool IsConcrete2D(const gert::Shape& shape)
{
    if (shape.GetDimNum() != 2U) {
        return false;
    }
    return shape.GetDim(0) >= 0 && shape.GetDim(1) >= 0;
}

ge::graphStatus SaveTiling(gert::TilingContext* context, const AddCustomTilingData& tiling)
{
    auto* rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (rawTilingData->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }

    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());

    // add_custom does not require a workspace.
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = 0U;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus TilingPrepare(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* xStorageShape = context->GetInputShape(0);
    const gert::StorageShape* yStorageShape = context->GetInputShape(1);
    const gert::TensorDesc* xDesc = context->GetInputDesc(0);
    const gert::TensorDesc* yDesc = context->GetInputDesc(1);
    if (xStorageShape == nullptr || yStorageShape == nullptr ||
        xDesc == nullptr || yDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& xShape = xStorageShape->GetOriginShape();
    const gert::Shape& yShape = yStorageShape->GetOriginShape();
    if (!IsConcrete2D(xShape) || !IsConcrete2D(yShape) || !IsSameShape(xShape, yShape)) {
        return ge::GRAPH_FAILED;
    }
    if (xDesc->GetDataType() != ge::DT_FLOAT16 || yDesc->GetDataType() != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }

    const int64_t shapeSize = xShape.GetShapeSize();
    if (shapeSize < 0 || static_cast<uint64_t>(shapeSize) >
                             static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        // The kernel uses 32-bit element offsets; larger tensors need a
        // different indexing scheme.
        return ge::GRAPH_FAILED;
    }

    AddCustomTilingData tiling;
    const uint32_t totalLength = static_cast<uint32_t>(shapeSize);

    if (totalLength == 0U) {
        tiling.set_totalLength(0U);
        tiling.set_blockLength(0U);
        tiling.set_tileLength(0U);
        tiling.set_tileNum(0U);
        context->SetBlockDim(1U);
        return SaveTiling(context, tiling);
    }

    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);

    uint64_t ubSize = 0U;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0U) {
        return ge::GRAPH_FAILED;
    }

    // Split the flattened 2D tensor across AIV cores. The block length is
    // rounded up so that every element is covered exactly once.
    uint64_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0U) {
        coreNum = 1U;
    }
    const uint64_t total = static_cast<uint64_t>(totalLength);
    uint64_t blockDim = std::min<uint64_t>(
        coreNum, std::max<uint64_t>(1U, (total + kMinElementsPerCore - 1U) / kMinElementsPerCore));
    uint64_t blockLength = (total + blockDim - 1U) / blockDim;
    blockDim = (total + blockLength - 1U) / blockLength;

    // Three queues (x, y and z) with double buffering determine the UB budget.
    const uint64_t bytesPerElement = static_cast<uint64_t>(kElementBytes) * 3U * kBufferNum;
    const uint64_t usableUb = ubSize > kReservedUbBytes ? ubSize - kReservedUbBytes : 0U;
    uint64_t maxTileElements = usableUb / bytesPerElement;
    maxTileElements = std::min<uint64_t>(
        maxTileElements, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
    uint32_t maxTileLength = AlignDown(static_cast<uint32_t>(maxTileElements), kAlignElements);
    if (maxTileLength < kAlignElements) {
        maxTileLength = kAlignElements;
    }

    uint32_t desiredTileLength =
        static_cast<uint32_t>((blockLength + kTilesPerBlock - 1U) / kTilesPerBlock);
    desiredTileLength = std::max(desiredTileLength, kAlignElements);
    desiredTileLength = AlignUp(desiredTileLength, kAlignElements);

    const uint32_t tileLength = std::min(desiredTileLength, maxTileLength);
    const uint64_t tileNum64 =
        (blockLength + static_cast<uint64_t>(tileLength) - 1U) / static_cast<uint64_t>(tileLength);
    const uint32_t tileNum = static_cast<uint32_t>(tileNum64);

    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(static_cast<uint32_t>(blockLength));
    tiling.set_tileLength(tileLength);
    tiling.set_tileNum(tileNum);

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    return SaveTiling(context, tiling);
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* yShape = context->GetInputShape(1);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 2U || yShape->GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < xShape->GetDimNum(); ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 ||
        context->GetInputDataType(1) != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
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

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .SetTilingParse(optiling::TilingPrepare);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
