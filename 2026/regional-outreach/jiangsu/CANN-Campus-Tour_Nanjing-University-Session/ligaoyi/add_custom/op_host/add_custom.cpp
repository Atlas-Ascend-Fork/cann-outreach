/**
 * @file add_custom.cpp
 *
 * Host side implementation of the AddCustom operator.
 *
 * Operator: AddCustom
 * Inputs  : x, y (float16, ND, 2-D, same shape [N2, N1])
 * Output  : z    (float16, ND, 2-D, shape [N2, N1])
 * Formula : z = x + y
 */

#include "add_custom_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace optiling {
namespace {
// Number of float16 elements processed by one UB tile. 4096 elements need
// 8 KiB per tensor and buffer; with double buffering and three tensors the
// total UB usage is about 48 KiB, which is safe on the supported SoCs.
constexpr uint32_t kTileLength = 4096;
// Do not spread very small tensors over all vector cores.
constexpr uint32_t kMinElementsPerCore = 4096;

inline bool CheckInputShapePair(const gert::StorageShape *xShape, const gert::StorageShape *yShape)
{
    if (xShape == nullptr || yShape == nullptr) {
        return false;
    }

    const gert::Shape &x = xShape->GetStorageShape();
    const gert::Shape &y = yShape->GetStorageShape();
    if (x.GetDimNum() != 2 || y.GetDimNum() != 2) {
        return false;
    }
    return x.GetDim(0) == y.GetDim(0) && x.GetDim(1) == y.GetDim(1);
}
} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *yShape = context->GetInputShape(1);
    if (!CheckInputShapePair(xShape, yShape)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t totalLength64 = xShape->GetStorageShape().GetShapeSize();
    if (totalLength64 < 0 ||
        static_cast<uint64_t>(totalLength64) > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(totalLength64);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t coreNum = 1;
    if (context->GetPlatformInfo() != nullptr) {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        coreNum = platform.GetCoreNumAiv();
    }
    if (coreNum == 0) {
        coreNum = 1;
    }

    uint32_t neededCoreNum = 1;
    if (totalLength > 0) {
        const uint64_t neededCoreNum64 =
            (static_cast<uint64_t>(totalLength) + kMinElementsPerCore - 1U) / kMinElementsPerCore;
        neededCoreNum = static_cast<uint32_t>(
            std::min<uint64_t>(neededCoreNum64, static_cast<uint64_t>(coreNum)));
        neededCoreNum = std::max<uint32_t>(neededCoreNum, 1U);
    }
    const uint32_t blockDim = std::max<uint32_t>(std::min<uint32_t>(coreNum, neededCoreNum), 1U);

    tiling->totalLength = totalLength;
    tiling->tileLength = kTileLength;

    context->SetBlockDim(blockDim);

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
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

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b");
    }
};

OP_ADD(AddCustom);
} // namespace ops
