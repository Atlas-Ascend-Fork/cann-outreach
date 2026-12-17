/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子分核与分块
 */
#include "register/op_def_registry.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
{
    const auto* desc = context->GetInputDesc(0);
    const auto* input = context->GetInputShape(0);
    auto* tiling = context->GetTilingData<SiluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (desc == nullptr || input == nullptr || tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto& shape = input->GetStorageShape();
    if (shape.GetDimNum() != 2 || shape.GetDim(0) != 8 || shape.GetDim(1) != 2048) {
        return ge::GRAPH_FAILED;
    }
    if (desc->GetDataType() == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0));
    } else if (desc->GetDataType() == ge::DT_FLOAT) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1));
    } else {
        return ge::GRAPH_FAILED;
    }

    // 每核处理一行，每行分 8 块。每块 256 个元素，两种精度均按 32 字节对齐。
    constexpr int64_t tilesPerRow = 8;
    tiling->totalNum = shape.GetDim(0) * shape.GetDim(1);
    tiling->blockFactor = shape.GetDim(1);
    tiling->ubFactor = tiling->blockFactor / tilesPerRow;
    context->SetBlockDim(static_cast<uint32_t>(shape.GetDim(0)));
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
