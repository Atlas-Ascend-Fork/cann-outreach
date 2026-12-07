#include <algorithm>
#include <limits>

#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {
namespace {
constexpr uint32_t kVectorWidth = 64;
constexpr uint32_t kRowTile = 8192;
constexpr uint32_t kShortRowTile = 4096;
constexpr uint32_t kColumnTile = 512;

uint64_t DivideRoundUp(uint64_t size, uint64_t divisor)
{
    return size / divisor + (size % divisor != 0);
}

ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* descriptor = context->GetInputDesc(0);
    auto* platformInfo = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<SoftmaxTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (input == nullptr || descriptor == nullptr || platformInfo == nullptr || tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const auto cores = platform.GetCoreNumAiv();
    if (cores == 0) {
        return ge::GRAPH_FAILED;
    }

    const auto& shape = input->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    const auto* attrs = context->GetAttrs();
    const auto* dim = attrs == nullptr ? nullptr : attrs->GetInt(0);
    const int64_t effectiveRank = rank == 0 ? 1 : rank;
    int64_t axis = dim == nullptr ? -1 : *dim;
    if (axis < 0) {
        axis += effectiveRank;
    }
    if (axis < 0 || axis >= effectiveRank) {
        return ge::GRAPH_FAILED;
    }

    uint64_t total = 1;
    uint64_t inner = 1;
    uint64_t axisLength = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t dimLength = shape.GetDim(i);
        if (dimLength < 0) {
            return ge::GRAPH_FAILED;
        }
        const auto length = static_cast<uint64_t>(dimLength);
        if (length != 0 && (total > std::numeric_limits<uint64_t>::max() / length ||
            (i > axis && inner > std::numeric_limits<uint64_t>::max() / length))) {
            return ge::GRAPH_FAILED;
        }
        total *= length;
        if (i == axis) {
            axisLength = length;
        } else if (i > axis) {
            inner *= length;
        }
    }

    uint32_t tile = kVectorWidth;
    uint64_t tasks = 0;
    if (total != 0) {
        const uint64_t outer = total / axisLength / inner;
        if (inner == 1 && axisLength <= 2) {
            tile = kShortRowTile;
            tasks = DivideRoundUp(total, tile);
        } else if (inner == 1) {
            const auto length = std::min<uint64_t>(axisLength, kRowTile);
            tile = DivideRoundUp(length, kVectorWidth) * kVectorWidth;
            tasks = outer;
        } else {
            const auto length = std::min<uint64_t>(inner, kColumnTile);
            tile = DivideRoundUp(length, kVectorWidth) * kVectorWidth;
            tasks = outer * DivideRoundUp(inner, tile);
        }
    }

    uint64_t key;
    switch (descriptor->GetDataType()) {
        case ge::DT_FLOAT16:
            key = GET_TPL_TILING_KEY(SOFTMAX_FP16);
            break;
        case ge::DT_FLOAT:
            key = GET_TPL_TILING_KEY(SOFTMAX_FP32);
            break;
        case ge::DT_BF16:
            key = GET_TPL_TILING_KEY(SOFTMAX_BF16);
            break;
        default:
            return ge::GRAPH_FAILED;
    }
    tiling->totalNum = total;
    tiling->axisLength = axisLength;
    tiling->innerLength = inner;
    tiling->taskCount = tasks;
    tiling->tileLength = tile;
    workspace[0] = 0;
    context->SetBlockDim(std::max<uint64_t>(1, std::min<uint64_t>(cores, tasks)));
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

ge::graphStatus TilingParseForSoftmax(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);
}  // namespace optiling
