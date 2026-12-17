/*!
 * \file gelu_tiling.cpp
 * \brief Gelu tanh approximation: platform-driven tiling.
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {
using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t ALIGN_ELEMENTS = 16;
constexpr int64_t MAX_TILE_ELEMENTS = 1024;
// Explicit buffers use at most 28 bytes/element; reserve the rest for Tanh.
constexpr int64_t UB_BYTES_PER_ELEMENT = 64;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(coreNum <= 0 || ubSize < UB_BYTES_PER_ELEMENT * ALIGN_ELEMENTS,
        OP_LOGE(context, "Invalid vector core count or UB size"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);
    auto* inputDesc = context->GetInputDesc(0);
    auto* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Gelu supports float32 and float16"), return ge::GRAPH_FAILED);
    auto* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    const int64_t total = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(total < 0, OP_LOGE(context, "Invalid tensor size"), return ge::GRAPH_FAILED);
    int64_t usedCores = CeilDiv(total, MIN_SPLIT_THRESHOLD);
    usedCores = usedCores > coreNum ? coreNum : usedCores;
    usedCores = usedCores > 0 ? usedCores : 1;
    tiling->totalNum = total;
    tiling->blockFactor = CeilAlign(CeilDiv(total > 0 ? total : 1, usedCores), ALIGN_ELEMENTS);
    int64_t maxTile = static_cast<int64_t>(ubSize) / UB_BYTES_PER_ELEMENT / ALIGN_ELEMENTS * ALIGN_ELEMENTS;
    maxTile = maxTile > MAX_TILE_ELEMENTS ? MAX_TILE_ELEMENTS : maxTile;
    tiling->ubFactor = maxTile < tiling->blockFactor ? maxTile : tiling->blockFactor;
    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0)
                                                : GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1));
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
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
