#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"

#include "../op_kernel/add_custom_tiling_data.h"
#include "../op_kernel/add_custom_tiling_key.h"

namespace optiling {

constexpr uint32_t TILE_LENGTH = 1024;
constexpr uint32_t MAX_BLOCK_DIM = 8;

static ge::graphStatus AddCustomTilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* shapeX = context->GetInputShape(0);
    const gert::StorageShape* shapeY = context->GetInputShape(1);
    if (shapeX == nullptr || shapeY == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto& xShape = shapeX->GetStorageShape();
    const auto& yShape = shapeY->GetStorageShape();
    if (xShape.GetDimNum() != 2 || yShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    if (xShape.GetDim(0) != yShape.GetDim(0) ||
        xShape.GetDim(1) != yShape.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }

    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // The tiling template argument is named DT_X in add_custom_tiling_key.h.
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    const uint32_t totalLength =
        static_cast<uint32_t>(xShape.GetDim(0) * xShape.GetDim(1));

    AddCustomTilingData* tiling =
        context->GetTilingData<AddCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = totalLength;
    tiling->tileLength = TILE_LENGTH;

    const uint32_t tileCount =
        (totalLength + TILE_LENGTH - 1U) / TILE_LENGTH;
    const uint32_t blockDim =
        std::max<uint32_t>(1U, std::min<uint32_t>(MAX_BLOCK_DIM, tileCount));
    context->SetBlockDim(blockDim);

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0U;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddCustom(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddCustomCompileInfo {};

IMPL_OP_OPTILING(AddCustom)
    .Tiling(AddCustomTilingFunc)
    .TilingParse<AddCustomCompileInfo>(TilingParseForAddCustom);

}  // namespace optiling
