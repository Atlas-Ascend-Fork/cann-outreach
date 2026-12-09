/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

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

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 0; i < 3; ++i) {
        const auto* desc = context->GetInputDesc(i);
        const auto* shape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        const auto& storageShape = shape->GetStorageShape();
        if (desc->GetDataType() != dtype || storageShape.GetDimNum() != 2 ||
            storageShape.GetDim(0) != 8 || storageShape.GetDim(1) != 2048) {
            return ge::GRAPH_FAILED;
        }
    }
    const uint32_t totalNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();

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

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    constexpr uint32_t maxBlockDim = 16;
    constexpr uint32_t bufferCopies = 4; // Three inputs and one output.
    uint32_t blockDim = 1;
    while (blockDim * 2 <= coreNum && blockDim * 2 <= maxBlockDim) {
        blockDim *= 2;
    }
    const uint32_t blockLength = totalNum / blockDim;
    const uint32_t elementBytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const uint32_t alignLength = 32 / elementBytes;
    const uint64_t ubElements = ubSize / (bufferCopies * elementBytes);
    uint32_t tileLength = blockLength;
    while (tileLength > alignLength && tileLength > ubElements) {
        tileLength /= 2;
    }
    if (tileLength > ubElements) {
        return ge::GRAPH_FAILED;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockLength;
    tiling->ubFactor = tileLength;
    context->SetBlockDim(blockDim);
    const bool fixedTile = blockLength == 1024 && tileLength == blockLength;
    const uint64_t tilingKey = dtype == ge::DT_FLOAT16
        ? (fixedTile ? GET_TPL_TILING_KEY(CLIPBYVALUE_FP16_TILE1024) : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0))
        : (fixedTile ? GET_TPL_TILING_KEY(CLIPBYVALUE_FP32_TILE1024) : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
