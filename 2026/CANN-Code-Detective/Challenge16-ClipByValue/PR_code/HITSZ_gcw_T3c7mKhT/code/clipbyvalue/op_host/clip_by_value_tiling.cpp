/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"
namespace optiling {
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t MAX_TILE_ELEMENTS = 2048;
constexpr int64_t BUFFER_COUNT = 8;
constexpr int64_t DATA_BLOCK_BYTES = 32;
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
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT,
        OP_LOGE(context, "Only float16 and float32 are supported"), return ge::GRAPH_FAILED);
    const auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto& shape = inputShape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 2 || shape.GetDim(0) != 8 || shape.GetDim(1) != 2048,
        OP_LOGE(context, "Expected input shape (8, 2048)"), return ge::GRAPH_FAILED);
    // Bounds are elementwise tensors; scalar/broadcast bounds are unsupported.
    for (size_t inputIndex = 1; inputIndex < 3; ++inputIndex) {
        const auto boundDesc = context->GetInputDesc(inputIndex);
        OP_CHECK_NULL_WITH_CONTEXT(context, boundDesc);
        OP_CHECK_IF(boundDesc->GetDataType() != dtype,
            OP_LOGE(context, "Bound dtype must match x"), return ge::GRAPH_FAILED);
        const auto boundShape = context->GetInputShape(inputIndex);
        OP_CHECK_NULL_WITH_CONTEXT(context, boundShape);
        const auto& bound = boundShape->GetStorageShape();
        OP_CHECK_IF(bound.GetDimNum() != 2 || bound.GetDim(0) != 8 || bound.GetDim(1) != 2048,
            OP_LOGE(context, "Bound shape must match x"), return ge::GRAPH_FAILED);
    }
    const int64_t totalNum = shape.GetDim(0) * shape.GetDim(1);
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignElements = DATA_BLOCK_BYTES / typeSize;
    int64_t blockNum = totalNum / MIN_SPLIT_THRESHOLD;
    blockNum = blockNum < coreNum ? blockNum : coreNum;
    while (blockNum > 1 && (totalNum % blockNum != 0 || (totalNum / blockNum) % alignElements != 0)) {
        --blockNum;
    }
    const int64_t blockFactor = totalNum / blockNum;
    int64_t ubFactor = static_cast<int64_t>(ubSize / (BUFFER_COUNT * typeSize));
    ubFactor = ubFactor < MAX_TILE_ELEMENTS ? ubFactor : MAX_TILE_ELEMENTS;
    ubFactor = ubFactor < blockFactor ? ubFactor : blockFactor;
    ubFactor = ubFactor / alignElements * alignElements;
    OP_CHECK_IF(ubFactor == 0, OP_LOGE(context, "Insufficient UB memory"), return ge::GRAPH_FAILED);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->SetBlockDim(static_cast<uint32_t>(blockNum));
    const uint64_t tilingKey = dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
struct ClipByValueCompileInfo {};
IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);
}
