/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include <algorithm>
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

constexpr uint32_t MAX_BLOCKS = 16;
constexpr int64_t MAX_TILE_ELEMENTS = 2048;

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* xDesc = context->GetInputDesc(0);
    if (xDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = xDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t index = 0; index < 3; ++index) {
        const auto* input = context->GetInputShape(index);
        const auto* desc = context->GetInputDesc(index);
        if (input == nullptr || desc == nullptr || desc->GetDataType() != dtype) {
            return ge::GRAPH_FAILED;
        }
        const auto& shape = input->GetStorageShape();
        if (shape.GetDimNum() != 2 || shape.GetDim(0) != CLIP_BY_VALUE_ROWS ||
            shape.GetDim(1) != CLIP_BY_VALUE_COLUMNS) {
            return ge::GRAPH_FAILED;
        }
    }

    auto* platform = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<ClipByValueTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (platform == nullptr || tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto coreCount = platform_ascendc::PlatformAscendC(platform).GetCoreNumAiv();
    if (coreCount == 0) {
        return ge::GRAPH_FAILED;
    }

    // Power-of-two block counts evenly divide the fixed input and keep every DMA transfer aligned.
    uint32_t blockCount = 1;
    while (blockCount < MAX_BLOCKS && blockCount * 2U <= coreCount) {
        blockCount *= 2U;
    }
    tiling->totalNum = CLIP_BY_VALUE_ROWS * CLIP_BY_VALUE_COLUMNS;
    tiling->blockFactor = tiling->totalNum / blockCount;
    tiling->ubFactor = std::min(tiling->blockFactor, MAX_TILE_ELEMENTS);
    workspace[0] = 0;
    context->SetBlockDim(blockCount);
    const uint32_t schMode = dtype == ge::DT_FLOAT16 ? CLIPBYVALUE_TPL_SCH_MODE_0 : CLIPBYVALUE_TPL_SCH_MODE_1;
    ASCENDC_TPL_SEL_PARAM(context, schMode);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
