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
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t ALIGN_ELEMENTS = 256;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t MAX_TILE_ELEMENTS = 2048;
// Select tensor/scalar mode reserves 8 KiB on Atlas A2.
constexpr int64_t SELECT_RESERVED_BYTES = 8 * 1024;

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

    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT,
        OP_LOGE(context, "LessEqual requires float16 or float32"), return ge::GRAPH_FAILED);

    const int64_t elementBytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignElements = ALIGN_ELEMENTS;
    const int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum <= 0 || totalNum % alignElements != 0,
        OP_LOGE(context, "LessEqual requires a nonempty tensor with an element count divisible by 256"), return ge::GRAPH_FAILED);

    const int64_t targetCores = std::min(coreNum, CeilDiv(totalNum, MIN_SPLIT_THRESHOLD));
    const int64_t blockFactor = CeilAlign(CeilDiv(totalNum, targetCores), alignElements);
    // Double-buffered inputs and byte output, two half tensors, one bit per mask lane.
    const int64_t bytesPerAlignedGroup = alignElements * (4 * elementBytes + 6) + alignElements / 8;
    const int64_t availableUb = std::max<int64_t>(0, static_cast<int64_t>(ubSize) - SELECT_RESERVED_BYTES);
    const int64_t ubCapacity = availableUb / bytesPerAlignedGroup * alignElements;
    const int64_t ubFactor =
        FloorAlign(std::min({ubCapacity, blockFactor, MAX_TILE_ELEMENTS}), alignElements);
    OP_CHECK_IF(ubFactor == 0,
        OP_LOGE(context, "Insufficient UB for LessEqual queues"), return ge::GRAPH_FAILED);

    auto* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->GetRawTilingData()->SetDataSize(sizeof(LessEqualTilingData));

    context->SetBlockDim(static_cast<uint32_t>(CeilDiv(totalNum, blockFactor)));
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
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
