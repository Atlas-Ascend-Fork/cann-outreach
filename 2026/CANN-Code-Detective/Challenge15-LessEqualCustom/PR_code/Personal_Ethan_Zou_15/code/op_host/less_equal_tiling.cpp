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
#include <algorithm>
#include <limits>

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_BYTES_PER_CORE = 4096;
using LessEqualConfig::BLOCK_ALIGN_ELEMENTS;
using LessEqualConfig::TILE_ALIGN_ELEMENTS;
using LessEqualConfig::MAX_TILE_ELEMENTS;
using LessEqualConfig::SELECT_RESERVED_BYTES;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    ubSize = 0; // GetCoreMemSize returns void; a missing/unwritten resource must fail closed.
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
        OP_LOGE(context, "LessEqual supports only float32 and float16"), return ge::GRAPH_FAILED);
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
        const int64_t length = shape.GetDim(dim);
        OP_CHECK_IF(length < 0 || (length > 0 &&
            totalNum > std::numeric_limits<int64_t>::max() / typeSize / length),
            OP_LOGE(context, "Invalid or overflowing input shape"), return ge::GRAPH_FAILED);
        totalNum *= length;
    }
    // The task specifies two tensors of the same shape and dtype.
    for (size_t index = 1; index < 2; ++index) {
        auto otherDesc = context->GetInputDesc(index);
        auto otherShape = context->GetInputShape(index);
        OP_CHECK_NULL_WITH_CONTEXT(context, otherDesc);
        OP_CHECK_NULL_WITH_CONTEXT(context, otherShape);
        OP_CHECK_IF(otherDesc->GetDataType() != dtype,
            OP_LOGE(context, "Input dtypes must match"), return ge::GRAPH_FAILED);
        const auto& currentShape = otherShape->GetStorageShape();
        OP_CHECK_IF(currentShape.GetDimNum() != shape.GetDimNum(),
            OP_LOGE(context, "Input ranks must match"), return ge::GRAPH_FAILED);
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            OP_CHECK_IF(currentShape.GetDim(dim) != shape.GetDim(dim),
                OP_LOGE(context, "Input shapes must match"), return ge::GRAPH_FAILED);
        }
    }

    int64_t blockDim = 1;
    int64_t blockFactor = BLOCK_ALIGN_ELEMENTS;
    if (totalNum > 0) {
        const int64_t minElements = MIN_BYTES_PER_CORE / typeSize;
        const int64_t usedCores = std::min(coreNum, (totalNum - 1) / minElements + 1);
        const int64_t perCore = (totalNum - 1) / usedCores + 1;
        blockFactor = CeilAlign(perCore, BLOCK_ALIGN_ELEMENTS);
        blockDim = (totalNum - 1) / blockFactor + 1;
    }
    OP_CHECK_IF(ubSize <= SELECT_RESERVED_BYTES,
        OP_LOGE(context, "Insufficient UB for Select scratch"), return ge::GRAPH_FAILED);
    // Two double-buffered inputs (4*T), double-buffered byte output (2),
    // half ones + selected values (4), and a packed bit mask (1/8).
    // Round the per-element cost up and keep 8 KiB free for Select internals.
    const uint64_t capacity = (ubSize - SELECT_RESERVED_BYTES) / (4 * typeSize + 7);
    const int64_t ubFactor = FloorAlign(static_cast<int64_t>(std::min(capacity,
        static_cast<uint64_t>(std::min(blockFactor, MAX_TILE_ELEMENTS)))), TILE_ALIGN_ELEMENTS);
    OP_CHECK_IF(ubFactor == 0, OP_LOGE(context, "Insufficient UB for LessEqual queues"),
        return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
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
