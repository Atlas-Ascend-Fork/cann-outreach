/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

#include <algorithm>

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t DMA_ALIGNMENT_BYTES = 32;
constexpr int64_t MIN_CORE_ELEMENTS = 2048;
constexpr int64_t MAX_TILE_ELEMENTS = 2048;
constexpr uint64_t UB_RESERVE_BYTES = 2048;

static int64_t DivideUp(int64_t value, int64_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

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
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS ||
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    auto* tiling = context->GetTilingData<SiluTilingData>();
    if (inputShape == nullptr || inputDesc == nullptr || tiling == nullptr || coreNum <= 0) {
        return ge::GRAPH_FAILED;
    }

    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    const bool isHalf = dtype == ge::DT_FLOAT16;
    const int64_t itemBytes = isHalf ? 2 : 4;
    const int64_t alignElements = DMA_ALIGNMENT_BYTES / itemBytes;
    const int64_t total = inputShape->GetStorageShape().GetShapeSize();
    if (total < 0 || ubSize <= UB_RESERVE_BYTES) {
        return ge::GRAPH_FAILED;
    }

    // Keep four queue buffers and leave room for the Sigmoid library's scratch.
    const int64_t fit = static_cast<int64_t>((ubSize - UB_RESERVE_BYTES) / (4 * itemBytes + 16));
    const int64_t tileCapacity = std::min(MAX_TILE_ELEMENTS, fit / alignElements * alignElements);
    if (tileCapacity < alignElements) {
        return ge::GRAPH_FAILED;
    }

    int64_t blockFactor = alignElements;
    int64_t blockDim = 1;
    if (total > 0) {
        const int64_t requested = std::min(coreNum, DivideUp(total, MIN_CORE_ELEMENTS));
        const int64_t units = DivideUp(total, alignElements);
        blockFactor = DivideUp(units, requested) * alignElements;
        blockDim = DivideUp(total, blockFactor);
    }
    tiling->totalNum = total;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = std::min(tileCapacity, blockFactor);
    context->GetRawTilingData()->SetDataSize(sizeof(*tiling));
    context->SetBlockDim(blockDim);
    context->SetTilingKey(isHalf ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0)
                                 : GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
