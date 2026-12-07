/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现
 */

#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {

constexpr size_t WS_SYS_SIZE = 0;
constexpr int64_t VECTOR_ELEMENTS = 64;
constexpr int64_t SINGLE_TILE_ALIGNMENT_ELEMENTS = 128 / sizeof(float);
constexpr int64_t STREAMING_ALIGNMENT_ELEMENTS = 512 / sizeof(float);
constexpr int64_t MIN_CORE_ELEMENTS = 2048;
constexpr int64_t TILE_LIMIT = 4096;
constexpr int64_t QUEUE_BYTES_PER_ELEMENT = 6 * sizeof(float);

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

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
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

    LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto x = context->GetInputShape(0);
    auto y = context->GetInputShape(1);
    if (!x || !y || x->GetStorageShape() != y->GetStorageShape()) {
        return ge::GRAPH_FAILED;
    }
    const int64_t total = x->GetStorageShape().GetShapeSize();
    const int64_t capacity = ubSize / QUEUE_BYTES_PER_ELEMENT / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    if (total < 0 || capacity == 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t cores = std::min(coreNum, std::max<int64_t>(1, (total + MIN_CORE_ELEMENTS - 1) / MIN_CORE_ELEMENTS));
    // When the input fills the vector cores, align each GM region to 512 bytes.
    const int64_t alignment =
        total >= coreNum * MIN_CORE_ELEMENTS ? STREAMING_ALIGNMENT_ELEMENTS : SINGLE_TILE_ALIGNMENT_ELEMENTS;
    const int64_t groups = (total + alignment - 1) / alignment;
    const int64_t block = std::max<int64_t>(1, (groups + cores - 1) / cores) * alignment;
    tiling->totalNum = total;
    tiling->blockFactor = block;
    // Use more of UB when this reduces the number of launches per vector core
    // to a few DMA blocks. Keep the default tile for the long streaming loop.
    constexpr int64_t MEDIUM_CORE_ELEMENT_LIMIT = 4 * TILE_LIMIT;
    constexpr int64_t MEDIUM_TILE_LIMIT = 2 * TILE_LIMIT - STREAMING_ALIGNMENT_ELEMENTS;
    const bool mediumCore = block > TILE_LIMIT && block <= MEDIUM_CORE_ELEMENT_LIMIT;
    const int64_t streamingCapacity = capacity / STREAMING_ALIGNMENT_ELEMENTS * STREAMING_ALIGNMENT_ELEMENTS;
    const int64_t tileCapacity = mediumCore && streamingCapacity > TILE_LIMIT
        ? std::min(streamingCapacity, MEDIUM_TILE_LIMIT)
        : std::min(capacity, TILE_LIMIT);
    tiling->ubFactor = std::min(block, tileCapacity);
    const int64_t blockCount = std::max<int64_t>(1, (total + block - 1) / block);
    if (block > tiling->ubFactor) {
        const int64_t roundElements = blockCount * tiling->ubFactor;
        tiling->fullRounds = total / roundElements;
        tiling->tailElements = total % roundElements;
    } else {
        tiling->fullRounds = 0;
        tiling->tailElements = 0;
    }
    context->SetBlockDim(blockCount);
    constexpr uint64_t SINGLE_TILE_UB_BYTES = 3 * TILE_LIMIT * sizeof(float) + 2 * 256;
    if (block <= TILE_LIMIT && block == tiling->ubFactor && total > 0 && total <= UINT32_MAX && ubSize >= SINGLE_TILE_UB_BYTES) {
        constexpr int64_t DMA_ELEMENTS = 32 / sizeof(float);
        if (total % DMA_ELEMENTS == 0) {
            context->SetTilingKey(GET_TPL_TILING_KEY(LOGADDEXP_TPL_SINGLE_TILE));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(LOGADDEXP_TPL_SINGLE_TILE_TAIL));
        }
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling