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
constexpr int64_t UB_BLOCK_BYTES = 32;
constexpr int64_t QUEUE_SLOTS = 4;  // Two buffers each for input and output.
constexpr int64_t SIGMOID_BYTES_PER_ELEMENT = 2 * sizeof(float);
constexpr uint64_t UB_RESERVE_BYTES = 512;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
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

    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const auto dtype = inputDesc->GetDataType();
    const bool isHalf = dtype == ge::DT_FLOAT16;
    if ((!isHalf && dtype != ge::DT_FLOAT) || ubSize <= UB_RESERVE_BYTES) {
        return ge::GRAPH_FAILED;
    }

    const int64_t total = inputShape->GetStorageShape().GetShapeSize();
    if (total < 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t elementBytes = isHalf ? sizeof(uint16_t) : sizeof(float);
    const int64_t alignment = UB_BLOCK_BYTES / elementBytes;
    const int64_t requestedBlocks = std::min(coreNum, std::max<int64_t>(1, CeilDiv(total, MIN_SPLIT_THRESHOLD)));
    const int64_t block = CeilAlign(std::max<int64_t>(1, CeilDiv(total, requestedBlocks)), alignment);
    const auto ubCapacity = (ubSize - UB_RESERVE_BYTES) /
                            (QUEUE_SLOTS * elementBytes + SIGMOID_BYTES_PER_ELEMENT);
    const int64_t tile = FloorAlign(std::min<int64_t>(block, ubCapacity), alignment);
    if (tile == 0) {
        return ge::GRAPH_FAILED;
    }

    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = tile;
    context->SetBlockDim(std::max<int64_t>(1, CeilDiv(total, block)));
    const uint64_t key = isHalf ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0)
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
