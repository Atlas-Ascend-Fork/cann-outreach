/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    const auto* input = context->GetInputDesc(0);
    const auto* shape = context->GetInputShape(0);
    if (input == nullptr || shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = input->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const auto& dims = shape->GetStorageShape();
    const int64_t total = dims.GetShapeSize();
    if (total < 0) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<GeluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // Split whole tiles across cores. Only the last active core can have a short tile.
    constexpr int64_t tile = 256;
    constexpr int64_t maxBlocks = 8;
    const int64_t tiles = total == 0 ? 1 : 1 + (total - 1) / tile;
    const int64_t tilesPerBlock = 1 + (tiles - 1) / maxBlocks;
    const auto blockCount = static_cast<uint32_t>(1 + (tiles - 1) / tilesPerBlock);
    tiling->totalNum = total;
    tiling->blockFactor = tilesPerBlock * tile;
    tiling->ubFactor = tile;
    const uint64_t key = dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0)
                                                : GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
    auto* raw = context->GetRawTilingData();
    if (raw == nullptr) {
        return ge::GRAPH_FAILED;
    }
    raw->SetDataSize(sizeof(GeluTilingData));
    context->SetTilingKey(key);
    context->SetBlockDim(blockCount);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling