/*!
 * \file gelu_tiling.cpp
 * \brief Gelu tiling for Ascend 910B.
 */

#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr uint64_t UB_RESERVE_BYTES = 1024;

static int64_t CeilPositive(int64_t length, int64_t divisor)
{
    return 1 + (length - 1) / divisor;
}

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    auto* tiling = context->GetTilingData<GeluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);

    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    const bool halfInput = desc->GetDataType() == ge::DT_FLOAT16;
    if ((!halfInput && desc->GetDataType() != ge::DT_FLOAT) || cores <= 0 || ubBytes <= UB_RESERVE_BYTES ||
        total < 0 || total > std::numeric_limits<int64_t>::max() - NsGelu::TILE_ALIGNMENT) {
        return ge::GRAPH_FAILED;
    }

    // Bound the per-core range independently of the amount that fits in UB.
    const int64_t length = std::max<int64_t>(1, total);
    const int64_t requested = std::min(cores, CeilPositive(length, MIN_SPLIT_THRESHOLD));
    const int64_t block = CeilPositive(CeilPositive(length, requested), NsGelu::TILE_ALIGNMENT) *
                          NsGelu::TILE_ALIGNMENT;
    const uint64_t elementBytes = halfInput ? sizeof(uint16_t) : sizeof(float);
    const uint64_t floatPlanes = NsGelu::WORK_PLANES + NsGelu::TANH_PLANES + (halfInput ? 1 : 0);
    const uint64_t bytesPerElement = 2 * NsGelu::BUFFER_NUM * elementBytes + floatPlanes * sizeof(float);
    const int64_t capacity = std::min<uint64_t>(NsGelu::MAX_TILE, (ubBytes - UB_RESERVE_BYTES) / bytesPerElement);
    const int64_t tile = std::min(block, capacity) / NsGelu::TILE_ALIGNMENT * NsGelu::TILE_ALIGNMENT;
    if (tile == 0) {
        return ge::GRAPH_FAILED;
    }

    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = tile;
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(CeilPositive(length, block)));
    const uint64_t key = halfInput ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0)
                                   : GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);
} // namespace optiling
