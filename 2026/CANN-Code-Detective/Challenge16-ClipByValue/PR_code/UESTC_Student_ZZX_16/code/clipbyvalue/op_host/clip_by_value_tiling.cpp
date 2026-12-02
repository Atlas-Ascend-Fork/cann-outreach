#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

using ClipByValueConfig::kCopyAlignment;
using ClipByValueConfig::kMaxTileElements;
using ClipByValueConfig::kQueueDepth;
using ClipByValueConfig::kTensorQueueCount;
using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* lower = context->GetInputShape(1);
    const auto* upper = context->GetInputShape(2);
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* lowerDesc = context->GetInputDesc(1);
    const auto* upperDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    OP_CHECK_NULL_WITH_CONTEXT(context, lower);
    OP_CHECK_NULL_WITH_CONTEXT(context, upper);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, lowerDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, upperDesc);
    const auto dtype = inputDesc->GetDataType();
    const auto& shape = input->GetStorageShape();
    OP_CHECK_IF((dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) ||
        lowerDesc->GetDataType() != dtype || upperDesc->GetDataType() != dtype ||
        shape != lower->GetStorageShape() || shape != upper->GetStorageShape(),
        OP_LOGE(context, "ClipByValue requires matching float16 or float32 inputs"),
        return ge::GRAPH_FAILED);

    const int64_t total = shape.GetShapeSize();
    OP_CHECK_IF(total < 0 || total > UINT32_MAX,
        OP_LOGE(context, "Unsupported input size"), return ge::GRAPH_FAILED);
    auto* tiling = context->GetTilingData<ClipByValueTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(cores <= 0, OP_LOGE(context, "No vector cores available"), return ge::GRAPH_FAILED);

    const int64_t elementBytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignment = kCopyAlignment / elementBytes;
    const int64_t bufferBytesPerElement = kQueueDepth * kTensorQueueCount * elementBytes;
    const int64_t tileCapacity = FloorAlign(static_cast<int64_t>(ubSize) / bufferBytesPerElement, alignment);
    OP_CHECK_IF(tileCapacity < alignment,
        OP_LOGE(context, "Insufficient unified buffer capacity"), return ge::GRAPH_FAILED);
    const int64_t block = total == 0 ? alignment : CeilAlign(CeilDiv(total, cores), alignment);
    const int64_t maxTile = tileCapacity < kMaxTileElements ? tileCapacity : kMaxTileElements;
    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = block < maxTile ? block : maxTile;
    workspace[0] = 0;
    context->SetBlockDim(total == 0 ? 1 : CeilDiv(total, block));
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
                                               : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue)
    .Tiling(ClipByValueTilingFunc)
    .TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
