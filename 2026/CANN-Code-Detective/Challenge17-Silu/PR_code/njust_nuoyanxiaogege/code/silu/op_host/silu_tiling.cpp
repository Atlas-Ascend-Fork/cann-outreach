/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {


static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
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
    // Challenge17 defines a single ND shape. Both dtypes have aligned 256-element tiles.
    if (dims.GetDimNum() != 2 || dims.GetDim(0) != 8 || dims.GetDim(1) != 2048) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<SiluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    constexpr uint32_t blockCount = 8;
    constexpr uint32_t tilesPerBlock = 8;
    const auto total = dims.GetDim(0) * dims.GetDim(1);
    tiling->totalNum = total;
    tiling->blockFactor = total / blockCount;
    tiling->ubFactor = tiling->blockFactor / tilesPerBlock;
    const uint64_t key = dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0)
                                                : GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);
    context->SetTilingKey(key);
    context->SetBlockDim(blockCount);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
