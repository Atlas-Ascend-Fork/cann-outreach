/*!
 * \file softmax_tiling.cpp
 * \brief Softmax tiling for arbitrary axes, FP16/FP32/BF16 and bounded UB use.
 */
#include <algorithm>
#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

static const gert::Shape g_scalarShape = {1};

// Avoid overflow in the usual (value + divisor - 1) / divisor expression.
static inline int64_t CeilDivPositive(int64_t value, int64_t divisor)
{
    return value / divisor + static_cast<int64_t>(value % divisor != 0);
}

static bool CheckedProduct(const gert::Shape& shape, int64_t begin, int64_t end, int64_t& result)
{
    result = 1;
    // Handle zero dimensions before multiplying, including very large empty shapes.
    for (int64_t i = begin; i < end; ++i) {
        if (shape.GetDim(i) == 0) {
            result = 0;
            return true;
        }
    }
    for (int64_t i = begin; i < end; ++i) {
        const int64_t extent = shape.GetDim(i);
        if (extent < 0 || (extent != 0 && result > std::numeric_limits<int64_t>::max() / extent)) {
            return false;
        }
        result *= extent;
    }
    return true;
}

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;

    // GetTilingData returns raw storage: never rely on member default initializers.
    tiling->totalNum = 0;
    tiling->blockFactor = 0;
    tiling->ubFactor = 0;
    tiling->reduceNum = 0;
    tiling->innerNum = 0;
    context->SetBlockDim(1);

    int64_t typeBytes = 0;
    uint64_t tilingKey = 0;
    switch (inputDesc->GetDataType()) {
        case ge::DT_FLOAT16:
            typeBytes = 2;
            tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
            break;
        case ge::DT_FLOAT:
            typeBytes = 4;
            tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
            break;
        case ge::DT_BF16:
            typeBytes = 2;
            tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
            break;
        default:
            OP_LOGE(context, "Softmax supports only FP16, FP32 and BF16");
            return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    // The op definition requires contiguous ND storage. A scalar behaves as [1].
    const gert::Shape& storageShape = inputShape->GetStorageShape();
    const gert::Shape& shape = storageShape.GetDimNum() == 0 ? g_scalarShape : storageShape;
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    int64_t dim = -1;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(dim < 0 || dim >= rank,
        OP_LOGE(context, "Softmax dim is out of range"), return ge::GRAPH_FAILED);
    for (int64_t i = 0; i < rank; ++i) {
        OP_CHECK_IF(shape.GetDim(i) < 0,
            OP_LOGE(context, "Softmax requires concrete nonnegative dimensions"), return ge::GRAPH_FAILED);
    }

    int64_t total = 0;
    int64_t inner = 0;
    OP_CHECK_IF(!CheckedProduct(shape, 0, rank, total),
        OP_LOGE(context, "Softmax element count overflows int64"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckedProduct(shape, dim + 1, rank, inner),
        OP_LOGE(context, "Softmax inner size overflows int64"), return ge::GRAPH_FAILED);
    const int64_t reduce = shape.GetDim(dim);
    tiling->totalNum = total;
    tiling->reduceNum = reduce;
    tiling->innerNum = inner;
    if (total == 0) {
        // No divisions, allocations or device memory accesses for an empty tensor.
        return ge::GRAPH_SUCCESS;
    }

    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0,
        OP_LOGE(context, "Softmax AIV core count is zero"), return ge::GRAPH_FAILED);
    uint64_t ubBytes = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);

    const int64_t rows = total / reduce;
    const int64_t outer = rows / inner;
    const bool scalarReduction = reduce == 1;
    // Last-axis/scalar buffers: input/output + FP32 work + reduction workspace.
    // Other axes: input/output + five FP32 vectors (work,max,sum,correction,next).
    const bool contiguousReduction = inner == 1 || scalarReduction;
    const int64_t bytesPerElement = 2 * typeBytes + (contiguousReduction ? 8 : 20);
    const int64_t fixedBytes = SoftmaxConfig::UB_RESERVE +
        (contiguousReduction ? SoftmaxConfig::REDUCE_EXTRA : 0);
    OP_CHECK_IF(ubBytes <= static_cast<uint64_t>(fixedBytes),
        OP_LOGE(context, "Softmax UB is too small"), return ge::GRAPH_FAILED);
    const uint64_t availableElements = (ubBytes - static_cast<uint64_t>(fixedBytes)) /
        static_cast<uint64_t>(bytesPerElement);
    const int64_t budgetTile = static_cast<int64_t>(std::min<uint64_t>(
        availableElements, static_cast<uint64_t>(SoftmaxConfig::MAX_TILE))) /
        SoftmaxConfig::TILE_ALIGN * SoftmaxConfig::TILE_ALIGN;
    OP_CHECK_IF(budgetTile < SoftmaxConfig::TILE_ALIGN,
        OP_LOGE(context, "Softmax UB cannot hold a minimum tile"), return ge::GRAPH_FAILED);
    const int64_t logicalWidth = scalarReduction ? total : (contiguousReduction ? reduce : inner);
    const int64_t cappedWidth = std::min(logicalWidth, SoftmaxConfig::MAX_TILE);
    const int64_t alignedWidth = CeilDivPositive(cappedWidth, SoftmaxConfig::TILE_ALIGN) *
        SoftmaxConfig::TILE_ALIGN;
    int64_t tile = std::min(alignedWidth, budgetTile);
    if (!contiguousReduction && outer < coreNum) {
        // Split a small number of outer groups across cores by assigning
        // disjoint, aligned inner tiles; every lane still owns its whole axis.
        const int64_t desiredTiles = CeilDivPositive(coreNum, outer);
        const int64_t parallelWidth = std::min(
            CeilDivPositive(inner, desiredTiles), SoftmaxConfig::MAX_TILE);
        const int64_t parallelTile = CeilDivPositive(parallelWidth, SoftmaxConfig::TILE_ALIGN) *
            SoftmaxConfig::TILE_ALIGN;
        tile = std::min(tile, parallelTile);
    }
    tiling->ubFactor = tile;

    // Length-one axes are elementwise and are processed as flat contiguous
    // tiles. Other work items are rows (last axis) or inner tiles (other axes).
    int64_t workItems = scalarReduction ? CeilDivPositive(total, tile) : rows;
    if (!contiguousReduction) {
        const int64_t tilesPerOuter = CeilDivPositive(inner, tile);
        OP_CHECK_IF(outer > std::numeric_limits<int64_t>::max() / tilesPerOuter,
            OP_LOGE(context, "Softmax work item count overflows int64"), return ge::GRAPH_FAILED);
        workItems = outer * tilesPerOuter;
    }
    const int64_t usedCores = std::min(workItems, coreNum);
    const int64_t itemsPerCore = CeilDivPositive(workItems, usedCores);
    const int64_t blockDim = CeilDivPositive(workItems, itemsPerCore);
    tiling->blockFactor = itemsPerCore;
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};
IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling

