/*!
 * \file tanh_tiling.cpp
 * \brief Tanh 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/tanh_tiling_data.h"
#include "../op_kernel/tanh_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t VECTOR_ELEMENTS = 64;
constexpr int64_t MAX_TILE_ELEMENTS = 1024;
constexpr int64_t QUEUE_BUFFERS = 2;
constexpr int64_t FP32_WORK_BUFFERS = 3;
constexpr int64_t SELECT_SCRATCH_BYTES = 8 * 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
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

static ge::graphStatus TanhTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    TanhTilingData* tiling = context->GetTilingData<TanhTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT,
        OP_LOGE(context, "Tanh only supports FLOAT16 and FLOAT"), return ge::GRAPH_FAILED);

    const int64_t total = EnsureNotScalar(inputShape->GetStorageShape()).GetShapeSize();
    OP_CHECK_IF(total < 0, OP_LOGE(context, "Invalid input size"), return ge::GRAPH_FAILED);
    const int64_t elementBytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    // Input/output queues, three FP32 work buffers and a packed sign mask.
    // One byte per element conservatively covers the mask and its 32-byte rounding.
    const int64_t bytesPerElement = 2 * QUEUE_BUFFERS * elementBytes + FP32_WORK_BUFFERS * 4 + 1;
    // Atlas A2 reserves 8 KiB for Select in tensor-tensor mode.
    const int64_t ubLimit = (static_cast<int64_t>(ubSize) - SELECT_SCRATCH_BYTES) / bytesPerElement;
    const int64_t tileLimit = ubLimit < MAX_TILE_ELEMENTS ? ubLimit : MAX_TILE_ELEMENTS;
    const int64_t tile = tileLimit / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    OP_CHECK_IF(tile <= 0, OP_LOGE(context, "Insufficient UB for a Tanh tile"), return ge::GRAPH_FAILED);

    int64_t block = VECTOR_ELEMENTS;
    int64_t activeCores = 1;
    if (total > 0) {
        const int64_t desiredCores = (total - 1) / MIN_SPLIT_THRESHOLD + 1;
        const int64_t usedCores = desiredCores < coreNum ? desiredCores : coreNum;
        const int64_t elementsPerCore = (total - 1) / usedCores + 1;
        block = ((elementsPerCore - 1) / VECTOR_ELEMENTS + 1) * VECTOR_ELEMENTS;
        activeCores = (total - 1) / block + 1;
    }
    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = tile;
    context->SetBlockDim(static_cast<uint32_t>(activeCores));
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(TANH_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(TANH_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForTanh([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct TanhCompileInfo {};

IMPL_OP_OPTILING(Tanh).Tiling(TanhTilingFunc).TilingParse<TanhCompileInfo>(TilingParseForTanh);

} // namespace optiling
