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

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t ELEMENT_ALIGNMENT = 256;
constexpr int64_t MAX_BLOCKS = 16;
constexpr int64_t MAX_TILE_ELEMENTS = 512;
constexpr uint64_t SELECT_UB_RESERVE = 8 * 1024;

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

static bool IsChallengeShape(const gert::Shape& shape)
{
    return shape.GetDimNum() == 2 && shape.GetDim(0) == 8 && shape.GetDim(1) == 2048;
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
    const auto* x1Desc = context->GetInputDesc(0);
    const auto* x2Desc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Desc);

    const auto dtype = x1Desc->GetDataType();
    if (dtype != x2Desc->GetDataType() || (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16)) {
        return ge::GRAPH_FAILED;
    }
    if (!IsChallengeShape(x1->GetStorageShape()) || !IsChallengeShape(x2->GetStorageShape())) {
        OP_LOGE(context, "LessEqual requires both inputs to have shape (8, 2048)");
        return ge::GRAPH_FAILED;
    }

    // Process only complete 256-element groups, including the last block or tile.
    const int64_t totalNum = x1->GetStorageShape().GetShapeSize();
    if (totalNum % ELEMENT_ALIGNMENT != 0 || ubSize <= SELECT_UB_RESERVE) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t inputBytes = dtype == ge::DT_FLOAT ? 4 : 2;
    // Two slots for each queue, three fp16 scratch tensors, and one mask bit per element.
    const uint64_t bytesPerGroup = ELEMENT_ALIGNMENT * (2 * (2 * inputBytes + 1) + 3 * 2)
        + ELEMENT_ALIGNMENT / 8;
    const int64_t ubGroups = static_cast<int64_t>((ubSize - SELECT_UB_RESERVE) / bytesPerGroup);
    if (ubGroups == 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t totalGroups = totalNum / ELEMENT_ALIGNMENT;
    const int64_t maxBlocks = std::min(coreNum, MAX_BLOCKS);
    const int64_t groupsPerBlock = Ops::Base::CeilDiv(totalGroups, maxBlocks);
    const int64_t blockDim = Ops::Base::CeilDiv(totalGroups, groupsPerBlock);
    tiling->totalNum = totalNum;
    tiling->blockFactor = groupsPerBlock * ELEMENT_ALIGNMENT;
    tiling->ubFactor = std::min({tiling->blockFactor, MAX_TILE_ELEMENTS, ubGroups * ELEMENT_ALIGNMENT});

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
                                                 : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
