#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t DMA_ALIGNMENT = 32;
constexpr int64_t SPLIT_THRESHOLD = 1024;
constexpr int64_t MAX_TILE_ELEMENTS = 512;
constexpr uint64_t UB_RESERVE = 8192;
constexpr uint64_t QUEUE_SLOTS = 8; // Three inputs and one output, each double buffered.

int64_t CeilDiv(int64_t size, int64_t divisor)
{
    return size / divisor + (size % divisor != 0);
}
} // namespace

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* xDesc = context->GetInputDesc(0);
    auto* platformInfo = context->GetPlatformInfo();
    auto* raw = context->GetRawTilingData();
    auto* tiling = context->GetTilingData<ClipByValueTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!x || !xDesc || !platformInfo || !raw || !tiling || !workspace) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = xDesc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = x->GetStorageShape();
    for (size_t i = 1; i < 3; ++i) {
        const auto* bound = context->GetInputShape(i);
        const auto* desc = context->GetInputDesc(i);
        if (bound == nullptr || desc == nullptr || desc->GetDataType() != dtype) {
            return ge::GRAPH_FAILED;
        }
        const auto& boundShape = bound->GetStorageShape();
        if (boundShape.GetDimNum() != shape.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            if (boundShape.GetDim(dim) != shape.GetDim(dim) || shape.GetDim(dim) < 0) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    const int64_t total = shape.GetDimNum() == 0 ? 1 : shape.GetShapeSize();
    if (total < 0 || total > std::numeric_limits<int64_t>::max() - DMA_ALIGNMENT) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (cores <= 0 || ubSize < UB_RESERVE + QUEUE_SLOTS * DMA_ALIGNMENT) {
        return ge::GRAPH_FAILED;
    }

    const int64_t bytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignment = DMA_ALIGNMENT / bytes;
    const int64_t targetBlocks = std::min(cores, std::max<int64_t>(1, CeilDiv(total, SPLIT_THRESHOLD)));
    const int64_t blockFactor = std::max(alignment,
        CeilDiv(CeilDiv(total, targetBlocks), alignment) * alignment);
    const int64_t capacity = static_cast<int64_t>((ubSize - UB_RESERVE) / (QUEUE_SLOTS * DMA_ALIGNMENT))
        * alignment;
    tiling->totalNum = total;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = std::min({capacity, blockFactor, MAX_TILE_ELEMENTS});
    raw->SetDataSize(sizeof(ClipByValueTilingData));
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, CeilDiv(total, blockFactor))));
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};
IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc)
    .TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);
} // namespace optiling
