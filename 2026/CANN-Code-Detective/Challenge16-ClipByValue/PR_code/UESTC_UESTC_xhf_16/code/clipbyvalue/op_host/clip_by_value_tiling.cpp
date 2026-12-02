/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

constexpr int64_t TARGET_BLOCK_ELEMENTS = 1024;
constexpr uint64_t UB_RESERVE_BYTES = 256;

static int64_t DivideUp(int64_t value, int64_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* inputShape = context->GetInputShape(0);
    auto* platformInfo = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<ClipByValueTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!inputDesc || !inputShape || !platformInfo || !tiling || !workspace) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = inputShape->GetStorageShape();
    for (size_t input = 1; input < 3; ++input) {
        const auto* desc = context->GetInputDesc(input);
        const auto* boundShape = context->GetInputShape(input);
        if (!desc || !boundShape || desc->GetDataType() != dtype) {
            return ge::GRAPH_FAILED;
        }
        const auto& bound = boundShape->GetStorageShape();
        if (bound.GetDimNum() != shape.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            if (bound.GetDim(dim) != shape.GetDim(dim)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    int64_t total = 1;
    for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
        const int64_t extent = shape.GetDim(dim);
        if (extent < 0 || (extent > 0 && total > std::numeric_limits<int64_t>::max() / extent)) {
            return ge::GRAPH_FAILED;
        }
        total *= extent;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t availableCores = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (availableCores <= 0 || ubSize <= UB_RESERVE_BYTES) {
        return ge::GRAPH_FAILED;
    }
    const int64_t elementBytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignment = CLIP_BY_VALUE_ALIGNMENT_BYTES / elementBytes;
    // UB holds three input queues and one output queue, each with two buffers.
    const uint64_t bytesPerElement = 4 * CLIP_BY_VALUE_BUFFER_COUNT * elementBytes;
    const auto capacity = std::min<uint64_t>(TARGET_BLOCK_ELEMENTS, (ubSize - UB_RESERVE_BYTES) / bytesPerElement);
    const int64_t maxTile = capacity / alignment * alignment;
    if (maxTile == 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t coreTarget = std::max<int64_t>(1, std::min(availableCores, DivideUp(total, TARGET_BLOCK_ELEMENTS)));
    const int64_t blockUnits = std::max<int64_t>(1, DivideUp(DivideUp(total, coreTarget), alignment));
    if (blockUnits > std::numeric_limits<int64_t>::max() / alignment) {
        return ge::GRAPH_FAILED;
    }
    const int64_t block = blockUnits * alignment;
    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = std::min(block, maxTile);
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, DivideUp(total, block))));
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(CLIP_BY_VALUE_FLOAT16)
                                                : GET_TPL_TILING_KEY(CLIP_BY_VALUE_FLOAT32));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
