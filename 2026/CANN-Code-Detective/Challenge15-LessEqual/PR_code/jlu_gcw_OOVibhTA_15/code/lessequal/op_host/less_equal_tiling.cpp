/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TILE_ALIGNMENT = 256; // 256 comparisons fill a 32-byte mask.
constexpr int64_t TARGET_TILE = 1024;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto* x1 = context->GetInputShape(0);
    const auto* x2 = context->GetInputShape(1);
    const auto* desc = context->GetInputDesc(0);
    const auto* secondDesc = context->GetInputDesc(1);
    if (!x1 || !x2 || !desc || !secondDesc || desc->GetDataType() != secondDesc->GetDataType()) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = x1->GetStorageShape();
    const auto& other = x2->GetStorageShape();
    if (shape.GetDimNum() != other.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) < 0 || shape.GetDim(i) != other.GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t total = shape.GetShapeSize();
    const int64_t blocks = std::max<int64_t>(1, std::min(coreNum, CeilDiv(total, TARGET_TILE)));
    tiling->totalNum = total;
    tiling->blockFactor = std::max(TILE_ALIGNMENT, CeilAlign(CeilDiv(total, blocks), TILE_ALIGNMENT));
    // Two inputs, a byte output, a packed mask and three half buffers fit in 16 bytes per lane.
    const int64_t ubLimit = static_cast<int64_t>(ubSize / (16 * TILE_ALIGNMENT)) * TILE_ALIGNMENT;
    if (ubLimit < TILE_ALIGNMENT) {
        return ge::GRAPH_FAILED;
    }
    tiling->ubFactor = std::min({ubLimit, TARGET_TILE, tiling->blockFactor});
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, CeilDiv(total, tiling->blockFactor))));
    const uint64_t tilingKey = dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
                                                       : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
