#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
constexpr uint32_t DTYPE_SIZE = 2;
constexpr uint32_t ALIGN_NUM = 16;
constexpr uint32_t BUFFER_NUM = 2;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }

    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &xStorage = xShape->GetStorageShape();
    const gert::Shape &yStorage = yShape->GetStorageShape();
    if (xStorage.GetDimNum() != 2 || yStorage.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    uint64_t n2 = static_cast<uint64_t>(xStorage.GetDim(0));
    uint64_t n1 = static_cast<uint64_t>(xStorage.GetDim(1));
    uint64_t totalLength = n2 * n1;

    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;

    if (totalLength == 0) {
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    if (static_cast<uint64_t>(coreNum) > totalLength) {
        coreNum = static_cast<uint32_t>(totalLength);
    }

    uint32_t coreDataNum = static_cast<uint32_t>(totalLength / coreNum);
    uint32_t lastCoreNum = static_cast<uint32_t>(
        totalLength - static_cast<uint64_t>(coreDataNum) * (coreNum - 1));

    uint64_t ubSize = platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB);
    uint32_t maxTileLength = static_cast<uint32_t>(ubSize / (3 * BUFFER_NUM * DTYPE_SIZE));
    maxTileLength = maxTileLength / ALIGN_NUM * ALIGN_NUM;
    if (maxTileLength < ALIGN_NUM) {
        maxTileLength = ALIGN_NUM;
    }

    uint32_t tileLength = (coreDataNum < maxTileLength) ? coreDataNum : maxTileLength;
    tileLength = (tileLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    if (tileLength > maxTileLength) {
        tileLength = maxTileLength;
    }
    if (tileLength == 0) {
        tileLength = ALIGN_NUM;
    }

    AddCustomTilingData tiling;
    tiling.set_totalLength(static_cast<uint32_t>(totalLength));
    tiling.set_coreDataNum(coreDataNum);
    tiling.set_lastCoreNum(lastCoreNum);
    tiling.set_tileLength(tileLength);

    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddCustom).InferShape(InferShape);
IMPL_OP_OPTILING(AddCustom).Tiling(optiling::TilingFunc);
}