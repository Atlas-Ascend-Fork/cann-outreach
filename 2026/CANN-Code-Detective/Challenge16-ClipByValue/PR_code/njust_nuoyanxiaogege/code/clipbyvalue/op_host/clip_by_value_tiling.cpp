/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include <algorithm>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t DMA_ALIGNMENT_BYTES = 32;
constexpr int64_t QUEUE_BUFFER_COUNT = 8;
constexpr int64_t PREFERRED_TILE = 512;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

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

    const auto* xDesc = context->GetInputDesc(0);
    const auto* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const auto dtype = xDesc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = xShape->GetStorageShape();
    for (size_t index = 1; index < 3; ++index) {
        const auto* boundDesc = context->GetInputDesc(index);
        const auto* boundShape = context->GetInputShape(index);
        if (boundDesc == nullptr || boundShape == nullptr || boundDesc->GetDataType() != dtype) {
            return ge::GRAPH_FAILED;
        }
        const auto& storage = boundShape->GetStorageShape();
        if (storage.GetDimNum() != shape.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            if (storage.GetDim(dim) != shape.GetDim(dim)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    const int64_t bytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignment = DMA_ALIGNMENT_BYTES / bytes;
    const int64_t total = shape.GetShapeSize();
    if (total < 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
                                                 : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    if (total == 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = alignment;
        tiling->ubFactor = alignment;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }
    const int64_t cores = std::min(coreNum, CeilDiv(total, MIN_SPLIT_THRESHOLD));
    const int64_t block = CeilAlign(CeilDiv(total, cores), alignment);
    const int64_t capacity = FloorAlign(static_cast<int64_t>(ubSize / (QUEUE_BUFFER_COUNT * bytes)), alignment);
    if (capacity < alignment) {
        return ge::GRAPH_FAILED;
    }

    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = std::min({block, capacity, PREFERRED_TILE});
    context->SetBlockDim(static_cast<uint32_t>(CeilDiv(total, block)));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
