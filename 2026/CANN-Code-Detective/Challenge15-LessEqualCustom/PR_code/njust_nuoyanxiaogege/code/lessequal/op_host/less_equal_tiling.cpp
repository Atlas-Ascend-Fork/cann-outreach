/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;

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

    const auto* x1 = context->GetInputDesc(0);
    const auto* x2 = context->GetInputDesc(1);
    const auto* shape1 = context->GetInputShape(0);
    const auto* shape2 = context->GetInputShape(1);
    if (!x1 || !x2 || !shape1 || !shape2 || x1->GetDataType() != x2->GetDataType()) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = x1->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const auto& a = shape1->GetStorageShape();
    const auto& b = shape2->GetStorageShape();
    if (a.GetDimNum() != 2 || b.GetDimNum() != 2 ||
        a.GetDim(0) != 8 || a.GetDim(1) != 2048 || b.GetDim(0) != 8 || b.GetDim(1) != 2048) {
        return ge::GRAPH_FAILED;
    }

    constexpr int64_t tile = 256;
    constexpr int64_t total = 8 * 2048;
    // Two slots per input/output queue, three working vectors, and a 32-byte mask.
    constexpr uint64_t fp32UbBytes = tile * (2 * (2 * 4 + 1) + 3 * 4 + 2) + tile / 8;
    if (ubSize < fp32UbBytes) {
        return ge::GRAPH_FAILED;
    }
    uint32_t blocks = 1;
    while (blocks < 8 && blocks * 2 <= coreNum) {
        blocks *= 2;
    }
    tiling->totalNum = total;
    tiling->blockFactor = total / blocks;
    tiling->ubFactor = tile;
    context->SetBlockDim(blocks);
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
