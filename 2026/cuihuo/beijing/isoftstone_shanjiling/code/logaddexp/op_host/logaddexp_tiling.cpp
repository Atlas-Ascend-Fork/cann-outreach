/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现
 */

#include <algorithm>
#include <limits>

#include "exe_graph/runtime/tiling_context.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {

namespace {
constexpr int64_t kBlockElements = LogaddexpConfig::kBlockBytes / sizeof(float);
constexpr int64_t kMinElementsPerCore = 1024;
constexpr uint64_t kUbReserveBytes = 1024;

constexpr int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return value / divisor + (value % divisor != 0 ? 1 : 0);
}

bool GetElementCount(const gert::TilingContext* context, int64_t& totalNum)
{
    const auto* x = context->GetInputShape(0);
    const auto* y = context->GetInputShape(1);
    const auto* xDesc = context->GetInputDesc(0);
    const auto* yDesc = context->GetInputDesc(1);
    if (x == nullptr || y == nullptr || xDesc == nullptr || yDesc == nullptr ||
        xDesc->GetDataType() != ge::DT_FLOAT || yDesc->GetDataType() != ge::DT_FLOAT) {
        return false;
    }

    const auto& xShape = x->GetStorageShape();
    const auto& yShape = y->GetStorageShape();
    const auto rank = xShape.GetDimNum();
    if (rank < 1 || rank > 2 || yShape.GetDimNum() != rank) {
        return false;
    }
    constexpr int64_t kMaxElements = std::numeric_limits<int64_t>::max() / sizeof(float);
    totalNum = 1;
    for (size_t axis = 0; axis < rank; ++axis) {
        const int64_t dim = xShape.GetDim(axis);
        if (dim < 0 || dim != yShape.GetDim(axis) ||
            (dim != 0 && totalNum > kMaxElements / dim)) {
            return false;
        }
        totalNum *= dim;
    }
    return true;
}
} // namespace

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
    int64_t totalNum = 0;
    if (context == nullptr || !GetElementCount(context, totalNum)) {
        return ge::GRAPH_FAILED;
    }

    auto* tiling = context->GetTilingData<LogaddexpTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    uint32_t blockDim = 1;
    if (totalNum > 0) {
        auto* platformInfo = context->GetPlatformInfo();
        if (platformInfo == nullptr) {
            return ge::GRAPH_FAILED;
        }
        platform_ascendc::PlatformAscendC platform(platformInfo);
        const int64_t coreNum = platform.GetCoreNumAiv();
        uint64_t ubSize = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        if (coreNum <= 0 || ubSize <= kUbReserveBytes) {
            return ge::GRAPH_FAILED;
        }

        // 先按 32 字节块切核，再在 Device 侧按实际元素数截断尾核。
        const int64_t blocks = CeilDiv(totalNum, kBlockElements);
        const int64_t requestedCores = std::min(coreNum, CeilDiv(totalNum, kMinElementsPerCore));
        blockFactor = CeilDiv(blocks, requestedCores) * kBlockElements;
        blockDim = static_cast<uint32_t>(CeilDiv(totalNum, blockFactor));

        const uint64_t ubElements = (ubSize - kUbReserveBytes) / LogaddexpConfig::kBytesPerElementInUb;
        const int64_t tileLimit = std::min(blockFactor, LogaddexpConfig::kMaxTileElements);
        const int64_t capped = static_cast<int64_t>(std::min(ubElements, static_cast<uint64_t>(tileLimit)));
        ubFactor = (capped / kBlockElements) * kBlockElements;
        if (ubFactor == 0) {
            return ge::GRAPH_FAILED;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    workspace[0] = 0;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling
