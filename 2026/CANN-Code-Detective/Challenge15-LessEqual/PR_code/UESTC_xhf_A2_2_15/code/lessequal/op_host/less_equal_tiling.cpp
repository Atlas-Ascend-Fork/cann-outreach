#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t BLOCK_ALIGNMENT = 32; // One DMA block of uint8_t outputs.
constexpr int64_t MIN_SPLIT = 1024;
constexpr uint64_t SELECT_RESERVE = 8192;

int64_t CeilDiv(int64_t size, int64_t divisor)
{
    return size / divisor + (size % divisor != 0);
}
} // namespace

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* x1 = context->GetInputShape(0);
    const auto* x2 = context->GetInputShape(1);
    const auto* x1Desc = context->GetInputDesc(0);
    const auto* x2Desc = context->GetInputDesc(1);
    auto* platformInfo = context->GetPlatformInfo();
    auto* raw = context->GetRawTilingData();
    auto* tiling = context->GetTilingData<LessEqualTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!x1 || !x2 || !x1Desc || !x2Desc || !platformInfo || !raw || !tiling || !workspace) {
        return ge::GRAPH_FAILED;
    }

    const auto dtype = x1Desc->GetDataType();
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) || dtype != x2Desc->GetDataType()) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = x1->GetStorageShape();
    const auto& other = x2->GetStorageShape();
    if (shape.GetDimNum() != other.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) != other.GetDim(i) || shape.GetDim(i) < 0) {
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t total = shape.GetShapeSize();
    if (total < 0 || total > std::numeric_limits<int64_t>::max() - BLOCK_ALIGNMENT) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // Allow up to 32 B per element plus the packed mask.
    if (cores <= 0 || ubSize < SELECT_RESERVE + 32 * LESS_EQUAL_TILE_ELEMENTS + LESS_EQUAL_TILE_ELEMENTS / 8) {
        return ge::GRAPH_FAILED;
    }
    const int64_t targetBlocks = std::min(cores, std::max<int64_t>(1, CeilDiv(total, MIN_SPLIT)));
    const int64_t blockFactor = std::max<int64_t>(BLOCK_ALIGNMENT,
        CeilDiv(CeilDiv(total, targetBlocks), BLOCK_ALIGNMENT) * BLOCK_ALIGNMENT);
    tiling->totalNum = total;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = LESS_EQUAL_TILE_ELEMENTS;
    raw->SetDataSize(sizeof(LessEqualTilingData));
    workspace[0] = 0U;
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, CeilDiv(total, blockFactor))));
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};
IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);
} // namespace optiling
