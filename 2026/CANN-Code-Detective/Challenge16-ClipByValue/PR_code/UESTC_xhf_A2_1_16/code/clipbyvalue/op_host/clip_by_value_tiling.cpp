#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t kRows = 8;
constexpr int64_t kColumns = 2048;
constexpr int64_t kElements = kRows * kColumns;
constexpr int64_t kDmaAlignmentBytes = 32;
constexpr int64_t kMinElementsPerCore = 1024;
constexpr int64_t kPreferredTileElements = 512;
// Three input queues and one output queue, each with two slots.
constexpr uint64_t kBuffersPerElement = 8;
}

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    const auto* first = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, first);
    const auto dtype = first->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "ClipByValue supports float16 and float32"),
        return ge::GRAPH_FAILED);
    for (size_t i = 0; i < 3; ++i) {
        const auto* desc = context->GetInputDesc(i);
        const auto* shape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        const auto& dims = shape->GetStorageShape();
        OP_CHECK_IF(desc->GetDataType() != dtype || dims.GetDimNum() != 2 ||
                    dims.GetDim(0) != kRows || dims.GetDim(1) != kColumns,
            OP_LOGE(context, "ClipByValue requires three (8, 2048) inputs of the same type"),
            return ge::GRAPH_FAILED);
    }

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t availableCores = platform.GetCoreNumAiv();
    OP_CHECK_IF(availableCores <= 0, OP_LOGE(context, "No AIV core available"), return ge::GRAPH_FAILED);
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);

    const int64_t elementBytes = dtype == ge::DT_FLOAT ? 4 : 2;
    const int64_t alignment = kDmaAlignmentBytes / elementBytes;
    const int64_t alignedBlocks = kElements / alignment;
    int64_t cores = std::min(availableCores, kElements / kMinElementsPerCore);
    while (alignedBlocks % cores != 0) {
        --cores;
    }

    const int64_t blockElements = kElements / cores;
    const int64_t tileCapacity = static_cast<int64_t>(ubBytes / (kBuffersPerElement * elementBytes));
    const int64_t tileElements = std::min({kPreferredTileElements, blockElements, tileCapacity / alignment * alignment});
    OP_CHECK_IF(tileElements == 0, OP_LOGE(context, "Insufficient vector UB space"), return ge::GRAPH_FAILED);

    auto* data = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    data->totalNum = kElements;
    data->blockFactor = blockElements;
    data->ubFactor = tileElements;
    context->GetRawTilingData()->SetDataSize(sizeof(ClipByValueTilingData));
    context->SetBlockDim(static_cast<uint32_t>(cores));
    if (dtype == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    }
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};
static ge::graphStatus TilingParseForClipByValue(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);
} // namespace optiling
