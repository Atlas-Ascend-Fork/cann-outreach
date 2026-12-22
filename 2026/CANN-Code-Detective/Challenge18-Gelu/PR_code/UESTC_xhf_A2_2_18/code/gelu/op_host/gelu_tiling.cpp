/*!
 * \file gelu_tiling.cpp
 * \brief Gelu operator tiling
 */
#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t MAX_TILE_ELEMENTS = 1024;
constexpr int64_t DMA_ALIGNMENT = 32;
// Reserve UB for double-buffered queues, FP32 intermediates, and Tanh workspace.
constexpr uint64_t UB_BYTES_PER_TILE_ELEMENT = 128;

static int64_t DivideRoundUp(int64_t n, int64_t d)
{
    return n / d + (n % d != 0);
}

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    auto* platform = context->GetPlatformInfo();
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* tiling = context->GetTilingData<GeluTilingData>();
    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, platform);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const bool isHalf = dtype == ge::DT_FLOAT16;
    const int64_t total = inputShape->GetStorageShape().GetShapeSize();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platform);
    const int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (total < 0 || coreNum <= 0 || ubSize == 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t alignment = DMA_ALIGNMENT / (isHalf ? 2 : 4);
    const int64_t capacity = std::min<int64_t>(
        MAX_TILE_ELEMENTS, ubSize / UB_BYTES_PER_TILE_ELEMENT);
    const int64_t tile = capacity / alignment * alignment;
    if (tile == 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t wanted = total == 0 ? 1 :
        std::min(coreNum, DivideRoundUp(total, MIN_SPLIT_THRESHOLD));
    int64_t block = total == 0 ? alignment : DivideRoundUp(total, wanted);
    if (wanted > 1) {
        block = DivideRoundUp(block, alignment) * alignment;
    }

    workspace[0] = WS_SYS_SIZE;
    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = tile;
    context->SetBlockDim(total == 0 ? 1 : DivideRoundUp(total, block));
    context->SetTilingKey(isHalf ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0) :
                                   GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
