/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
// Select uses AscendC-reserved UB beside the user buffers; keep head-room so a
// platform whose reserved region is larger than expected still fits.
constexpr int64_t UB_SAFETY_BYTES = 4096;
constexpr int64_t CORE_BLOCK_ALIGN = 32;   // elements; 32B for the uint8 output too
constexpr int64_t MIN_UB_FACTOR = LESSEQUAL_TILE_ALIGN_ELEMENTS;
constexpr int64_t QUEUE_BYTES_PER_ELEMENT = 4;     // x1/x2 VECIN: 2 queues x 2 buffers
constexpr int64_t EXTRA_BYTES_PER_ELEMENT = 7;     // y(2) + mask(1/8) + two half temporaries(4)
// 小张量按「每核最少元素数」收敛 blockDim，避免 48 核各搬 1.4KB 的 DMA/调度开销。
// A2 msprof 实测 kernel 时间：fp32 8 核(2048/核) 2.58us < 4 核 2.64us；
// fp16 4 核(4096/核) 2.34us < 8 核 2.60us。
constexpr int64_t MIN_ELEMS_PER_CORE_FP32 = 4096;
constexpr int64_t MIN_ELEMS_PER_CORE_FP16 = 4096;

static inline int64_t AlignUpValue(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

static inline int64_t AlignDownValue(int64_t value, int64_t align)
{
    return value / align * align;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    ubSize = 0;
    coreNum = 0;
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum must be positive"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// Product of every storage dimension; returns false on negative/overflowing shapes.
static bool TotalElementCount(const gert::Shape& shape, int64_t& totalNum)
{
    totalNum = 1;
    for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
        const int64_t length = shape.GetDim(dim);
        if (length < 0) {
            return false;
        }
        if (length != 0 && totalNum > INT64_MAX / length) {
            return false;
        }
        totalNum *= length;
    }
    return totalNum >= 0;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "LessEqual supports float32/float16 only"), return ge::GRAPH_FAILED);
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    int64_t totalNum = 0;
    OP_CHECK_IF(!TotalElementCount(inputShape->GetStorageShape(), totalNum),
        OP_LOGE(context, "input shape is negative or overflows int64"), return ge::GRAPH_FAILED);

    // No broadcast: the kernel reads x1/x2 with totalNum, so both inputs must
    // have the same element count or the shorter one would be read OOB.
    for (int32_t i = 1; i < 2; ++i) {
        auto otherShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, otherShape);
        int64_t otherNum = 0;
        OP_CHECK_IF(!TotalElementCount(otherShape->GetStorageShape(), otherNum),
            OP_LOGE(context, "input shape is negative or overflows int64"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(otherNum != totalNum,
            OP_LOGE(context, "LessEqual requires x1 and x2 to have equal element count"),
            return ge::GRAPH_FAILED);
    }

    // UB round size: the per-core tile never exceeds blockFactor. Allocating a
    // full-budget tile per core would waste ~(ubFactor-blockFactor) elements of
    // UB on every core and squeeze the Select/framework reserved region.
    const int64_t perElementBytes = QUEUE_BYTES_PER_ELEMENT * typeSize + EXTRA_BYTES_PER_ELEMENT;
    const int64_t budget = static_cast<int64_t>(ubSize) - static_cast<int64_t>(ubSize) / 10;

    // Per-core element block, aligned so both the T-typed inputs and the uint8
    // output start on a 32B boundary inside GM.
    int64_t activeCoreNum = coreNum;
    if (totalNum > 0) {
        const int64_t minElemsPerCore =
            dtype == ge::DT_FLOAT16 ? MIN_ELEMS_PER_CORE_FP16 : MIN_ELEMS_PER_CORE_FP32;
        activeCoreNum = totalNum / minElemsPerCore;
        if (activeCoreNum < 1) {
            activeCoreNum = 1;
        }
        if (activeCoreNum > coreNum) {
            activeCoreNum = coreNum;
        }
    }
    int64_t blockFactor = CORE_BLOCK_ALIGN;
    int64_t blockDim = 1;
    if (totalNum > 0) {
        blockFactor = AlignUpValue((totalNum + activeCoreNum - 1) / activeCoreNum, CORE_BLOCK_ALIGN);
        blockDim = (totalNum + blockFactor - 1) / blockFactor;
        if (blockDim > activeCoreNum) {
            blockDim = activeCoreNum;
        }
        if (blockDim < 1) {
            blockDim = 1;
        }
    }

    int64_t ubCap = AlignDownValue(budget / perElementBytes, LESSEQUAL_TILE_ALIGN_ELEMENTS);
    int64_t ubFactor = blockFactor < ubCap ? blockFactor : ubCap;
    ubFactor = AlignDownValue(ubFactor, LESSEQUAL_TILE_ALIGN_ELEMENTS);
    if (ubFactor < MIN_UB_FACTOR) {
        ubFactor = MIN_UB_FACTOR;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // tilingKey selects the kernel instantiation: float16 -> mode 0, float -> mode 1
    const uint64_t tilingKey = dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
