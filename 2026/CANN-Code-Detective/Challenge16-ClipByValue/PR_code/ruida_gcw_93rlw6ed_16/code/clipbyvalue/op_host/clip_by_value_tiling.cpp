/*!
 * \file clip_by_value_tiling.cpp
 * \brief 按输入元素数与设备实际资源切分，四条双缓冲队列共用 UB。
 */
#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t QUEUE_BUFFER_COUNT = 8;
constexpr int64_t DMA_BLOCK_BYTES = 32;

static int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

static ge::graphStatus ConfigureTiling(gert::TilingContext* context, uint64_t ubSize, int64_t coreNum)
{
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* inputShape = context->GetInputShape(0);
    auto* tiling = context->GetTilingData<ClipByValueTilingData>();
    if (inputDesc == nullptr || inputShape == nullptr || tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t total = inputShape->GetStorageShape().GetShapeSize();
    const int64_t alignment = DMA_BLOCK_BYTES / typeSize;
    const int64_t capacity = static_cast<int64_t>(ubSize / (QUEUE_BUFFER_COUNT * typeSize));
    const int64_t ubCapacity = capacity / alignment * alignment;
    if (total < 0 || ubCapacity < alignment) {
        return ge::GRAPH_FAILED;
    }
    const int64_t blocks = std::min(coreNum, std::max<int64_t>(1, CeilDiv(total, MIN_SPLIT_THRESHOLD)));
    const int64_t blockFactor = std::max(alignment, CeilDiv(CeilDiv(total, blocks), alignment) * alignment);
    tiling->totalNum = total;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = std::min(blockFactor, ubCapacity);
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, CeilDiv(total, blockFactor))));
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto* workspace = context->GetWorkspaceSizes(1);
    if (coreNum <= 0 || ubSize == 0 || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    return ConfigureTiling(context, ubSize, coreNum);
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
struct ClipByValueCompileInfo {};
IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);
} // namespace optiling
