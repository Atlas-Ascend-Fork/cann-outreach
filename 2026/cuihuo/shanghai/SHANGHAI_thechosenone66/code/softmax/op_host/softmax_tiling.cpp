/*!
 * \file softmax_tiling.cpp
 * \brief Softmax tiling over independent reduction slices.
 */
#include <algorithm>
#include <limits>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {
namespace {
// Select on 910B uses an 8 KiB UB immediate buffer.
constexpr int64_t UB_RESERVED_BYTES = 9 * 1024;
// Two I/O tiles, four FP32 tiles, and a packed comparison mask.
constexpr int64_t UB_BYTES_PER_ELEMENT = 25;
constexpr int64_t STRIDED_FP16_EXTRA_BYTES = 21;
constexpr int64_t MAX_TILE_ELEMENTS = 8192;

int64_t DivideRoundUp(int64_t value, int64_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

ge::graphStatus ResolveLayout(gert::TilingContext* context, SoftmaxTilingData& tiling)
{
    const auto* input = context->GetInputShape(0);
    if (input == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = input->GetStorageShape();
    const auto rank = static_cast<int64_t>(shape.GetDimNum());
    const auto* attrs = context->GetAttrs();
    const auto* dim = attrs == nullptr ? nullptr : attrs->GetInt(0);
    auto axis = dim == nullptr ? -1 : *dim;
    if (axis < 0) {
        axis += rank;
    }
    if (rank < 1 || rank > 5 || axis < 0 || axis >= rank) {
        OP_LOGE(context, "Softmax expects a rank from 1 to 5 and dim in [-rank, rank)");
        return ge::GRAPH_FAILED;
    }

    tiling.totalElements = 1;
    tiling.axisLength = shape.GetDim(axis);
    tiling.innerLength = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const auto length = shape.GetDim(i);
        if (length < 0 ||
            (length != 0 && tiling.totalElements > std::numeric_limits<int64_t>::max() / length) ||
            (i > axis && length != 0 && tiling.innerLength > std::numeric_limits<int64_t>::max() / length)) {
            return ge::GRAPH_FAILED;
        }
        tiling.totalElements *= length;
        if (i > axis) {
            tiling.innerLength *= length;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SelectType(gert::TilingContext* context, int64_t& elementBytes)
{
    const auto* input = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    switch (input->GetDataType()) {
        case ge::DT_FLOAT16:
            elementBytes = 2;
            context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_FP16));
            break;
        case ge::DT_FLOAT:
            elementBytes = 4;
            context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_FP32));
            break;
        case ge::DT_BF16:
            elementBytes = 2;
            context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_BF16));
            break;
        default:
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    auto* tiling = context->GetTilingData<SoftmaxTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    workspace[0] = 0;

    int64_t elementBytes = 0;
    if (ResolveLayout(context, *tiling) != ge::GRAPH_SUCCESS ||
        SelectType(context, elementBytes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    tiling->workUnits = 0;
    tiling->unitsPerCore = 1;
    tiling->outerPerUnit = 1;
    tiling->tileElements = 0;
    if (tiling->totalElements == 0) {
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    platform_ascendc::PlatformAscendC platform(platformInfo);
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const auto cores = static_cast<int64_t>(platform.GetCoreNumAiv());
    if (ubBytes <= UB_RESERVED_BYTES || cores <= 0) {
        return ge::GRAPH_FAILED;
    }
    const auto extraBytes = elementBytes == 2 && tiling->innerLength > 1 ? STRIDED_FP16_EXTRA_BYTES : 0;
    const auto capacity = std::min<int64_t>(
        MAX_TILE_ELEMENTS, (ubBytes - UB_RESERVED_BYTES) / (UB_BYTES_PER_ELEMENT + extraBytes));
    tiling->tileElements = capacity / SOFTMAX_COMPARE_LANES * SOFTMAX_COMPARE_LANES;
    if (tiling->tileElements == 0) {
        return ge::GRAPH_FAILED;
    }

    const auto rowElements = tiling->axisLength * tiling->innerLength;
    const auto outer = tiling->totalElements / rowElements;
    const auto elementsPerBlock = SOFTMAX_DMA_BYTES / elementBytes;
    if (tiling->innerLength == 1 && tiling->axisLength <= 2) {
        tiling->workUnits = DivideRoundUp(tiling->totalElements, tiling->tileElements);
    } else if (tiling->innerLength > 1 && tiling->innerLength % elementsPerBlock == 0) {
        tiling->tileElements = std::min<int64_t>(tiling->tileElements, SOFTMAX_COLUMN_TILE);
        tiling->workUnits = outer * DivideRoundUp(tiling->innerLength, tiling->tileElements);
    } else {
        if (tiling->innerLength > 1) {
            tiling->tileElements = std::min<int64_t>(tiling->tileElements, SOFTMAX_COLUMN_TILE);
        }
        // Keep unaligned write boundaries inside one core's work.
        int64_t alignedElements = elementsPerBlock;
        while (rowElements % alignedElements != 0) {
            alignedElements /= 2;
        }
        tiling->outerPerUnit = elementsPerBlock / alignedElements;
        tiling->workUnits = DivideRoundUp(outer, tiling->outerPerUnit);
    }
    tiling->unitsPerCore = DivideRoundUp(tiling->workUnits, cores);
    context->SetBlockDim(DivideRoundUp(tiling->workUnits, tiling->unitsPerCore));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};
IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);
} // namespace optiling
