/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */
#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {
using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t DATA_BLOCK_BYTES = 32;
constexpr int64_t QUEUE_BUFFER_COUNT = 4;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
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

static ge::graphStatus SetSiluTiling(gert::TilingContext* context, uint64_t ubSize, int64_t coreNum,
                                    int64_t typeSize, SiluTilingData* tiling)
{
    const auto* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    tiling->totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(tiling->totalNum <= 0, OP_LOGE(context, "empty input"), return ge::GRAPH_FAILED);
    const int64_t alignElements = DATA_BLOCK_BYTES / typeSize;
    const int64_t usedCores = std::min(coreNum, CeilDiv(tiling->totalNum, MIN_SPLIT_THRESHOLD));
    tiling->blockFactor = CeilAlign(CeilDiv(tiling->totalNum, usedCores), alignElements);
    // 两个输入/输出缓冲，另留一半 UB 给 Sigmoid 框架临时空间。
    const int64_t maxTile = FloorAlign(static_cast<int64_t>(ubSize / 2) /
                                          (QUEUE_BUFFER_COUNT * typeSize), alignElements);
    OP_CHECK_IF(maxTile <= 0, OP_LOGE(context, "UB is too small"), return ge::GRAPH_FAILED);
    tiling->ubFactor = std::min(tiling->blockFactor, maxTile);
    context->SetBlockDim(static_cast<uint32_t>(CeilDiv(tiling->totalNum, tiling->blockFactor)));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
                OP_LOGE(context, "unsupported dtype"), return ge::GRAPH_FAILED);
    auto* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    OP_CHECK_IF(SetSiluTiling(context, ubSize, coreNum, typeSize, tiling) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetSiluTiling error"), return ge::GRAPH_FAILED);
    const uint64_t tilingKey = dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
struct SiluCompileInfo {};
IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);
} // namespace optiling
