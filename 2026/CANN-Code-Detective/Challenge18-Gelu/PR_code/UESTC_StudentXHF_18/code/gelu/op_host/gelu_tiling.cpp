/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

#include <algorithm>

namespace optiling {

constexpr int64_t MIN_CORE_ELEMENTS = 1024;
constexpr int64_t MAX_TILE_ELEMENTS = 512;
constexpr int64_t VECTOR_ELEMENTS = 64; // One FP32 vector repeat, also aligned for FP16 DMA.
constexpr uint64_t UB_RESERVE_BYTES = 2048;
constexpr uint64_t QUEUE_SLOTS = 4; // Two input and two output slots.

static int64_t CeilDivide(int64_t value, int64_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

// Keep UB headroom for the stack-based Tanh API. FP16 needs two extra FP32 tiles for conversion.
static int64_t TileCapacity(uint64_t ubBytes, bool isHalf)
{
    if (ubBytes <= UB_RESERVE_BYTES) {
        return 0;
    }
    const uint64_t ioBytes = QUEUE_SLOTS * (isHalf ? sizeof(uint16_t) : sizeof(float));
    const uint64_t computeBytes = (isHalf ? 4U : 2U) * sizeof(float);
    const uint64_t fit = (ubBytes - UB_RESERVE_BYTES) / (ioBytes + computeBytes);
    const int64_t limit = static_cast<int64_t>(std::min<uint64_t>(fit, MAX_TILE_ELEMENTS));
    return limit / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
}

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    auto* raw = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (platformInfo == nullptr || shape == nullptr || desc == nullptr || raw == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const bool isHalf = dtype == ge::DT_FLOAT16;
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const int64_t tile = TileCapacity(ubBytes, isHalf);
    if (total < 0 || cores <= 0 || tile == 0) {
        return ge::GRAPH_FAILED;
    }
    auto* data = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    int64_t block = VECTOR_ELEMENTS;
    int64_t blocks = 1;
    if (total > 0) {
        const int64_t requested = std::min(cores, CeilDivide(total, MIN_CORE_ELEMENTS));
        const int64_t vectors = CeilDivide(total, VECTOR_ELEMENTS);
        block = CeilDivide(vectors, requested) * VECTOR_ELEMENTS;
        blocks = CeilDivide(total, block);
    }
    data->totalNum = total;
    data->blockFactor = block;
    data->ubFactor = std::min(tile, block);
    raw->SetDataSize(sizeof(GeluTilingData));
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(isHalf ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0)
                                 : GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
