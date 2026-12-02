/*!
 * \file leakyrelu_tiling.cpp
 * \brief Leakyrelu 算子 Tiling 实现
 */

#include <algorithm>
#include <limits>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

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

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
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

    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto* inputDesc = context->GetInputDesc(0);
    const auto* inputShape = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    const auto* slope = attrs == nullptr ? nullptr : attrs->GetAttrPointer<float>(0);
    if (inputDesc == nullptr || inputShape == nullptr || slope == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0 || (dim > 0 && totalNum > std::numeric_limits<int64_t>::max() / dim)) {
            return ge::GRAPH_FAILED;
        }
        totalNum *= dim;
    }
    const int64_t elementBytes = dtype == ge::DT_FLOAT ? sizeof(float) : 2;
    constexpr int64_t alignmentBytes = 32;
    const int64_t alignment = alignmentBytes / elementBytes;
    const auto ceilDiv = [](int64_t x, int64_t y) { return x / y + (x % y != 0); };
    const int64_t chunks = ceilDiv(totalNum, alignment);
    uint32_t targetBlocks = 1;
    while (targetBlocks < 8 && targetBlocks * 2 <= coreNum && targetBlocks * 2 <= chunks) {
        targetBlocks *= 2;
    }
    const int64_t chunksPerBlock = std::max<int64_t>(1, ceilDiv(chunks, targetBlocks));
    const uint32_t blockDim = static_cast<uint32_t>(std::max<int64_t>(1, ceilDiv(chunks, chunksPerBlock)));
    if (chunksPerBlock > std::numeric_limits<int64_t>::max() / alignment) {
        return ge::GRAPH_FAILED;
    }
    const int64_t blockFactor = chunksPerBlock * alignment;
    constexpr int64_t tilesPerBlock = 8;
    const int64_t bytesPerChunk = 4 * alignment * sizeof(float) + 2 * alignmentBytes;
    const int64_t maxUbChunks = ubSize / bytesPerChunk;
    if (maxUbChunks == 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t ubFactor = std::min(ceilDiv(chunksPerBlock, tilesPerBlock), maxUbChunks) * alignment;
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->negativeSlope = *slope;
    tiling->reserved = 0;
    context->SetBlockDim(blockDim);
    const uint64_t tilingKey = dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling
