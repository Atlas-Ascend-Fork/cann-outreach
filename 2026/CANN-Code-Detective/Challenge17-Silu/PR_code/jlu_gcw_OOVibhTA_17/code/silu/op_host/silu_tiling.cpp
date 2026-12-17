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
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TARGET_TILE = 1024;
constexpr int64_t VECTOR_BYTES = 256;
constexpr int64_t QUEUE_BUFFERS = 4; // Double-buffered input and output.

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

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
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

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    const int64_t elementBytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignment = VECTOR_BYTES / elementBytes;
    // Leave half of UB for the Sigmoid API's internal workspace.
    const int64_t ubVectors = static_cast<int64_t>(ubSize / (2 * QUEUE_BUFFERS * VECTOR_BYTES));
    if (total < 0 || ubVectors == 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t blocks = std::max<int64_t>(1, std::min(coreNum, CeilDiv(total, TARGET_TILE)));
    const int64_t perCore = std::max(alignment, CeilAlign(CeilDiv(total, blocks), alignment));
    tiling->totalNum = total;
    tiling->blockFactor = perCore;
    tiling->ubFactor = std::min({perCore, TARGET_TILE, ubVectors * alignment});
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, CeilDiv(total, perCore))));
    const uint64_t key = dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0)
                                                 : GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
