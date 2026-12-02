#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"

#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint64_t DMA_ALIGN_BYTES = 32;
constexpr uint64_t QUEUE_BUFFER_NUM = 2;
constexpr uint64_t QUEUE_COUNT = 2;

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context,
    uint64_t& ubSize,
    int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr =
        context->GetPlatformInfo();

    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform =
        platform_ascendc::PlatformAscendC(platformInfoPtr);

    coreNum = ascendcPlatform.GetCoreNumAiv();

    OP_CHECK_IF(
        coreNum <= 0,
        OP_LOGE(context, "AIV coreNum is invalid"),
        return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(
        platform_ascendc::CoreMemType::UB,
        ubSize);

    OP_CHECK_IF(
        ubSize < DMA_ALIGN_BYTES,
        OP_LOGE(context, "UB size is invalid"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(
    gert::TilingContext* context)
{
    size_t* currentWorkspace =
        context->GetWorkspaceSizes(1);

    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    currentWorkspace[0] = WS_SYS_SIZE;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SqrtTilingFunc(
    gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;

    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum)
            != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* inputShape =
        context->GetInputShape(0);

    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    const int64_t totalNum =
        inputShape->GetStorageShape().GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);

    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const auto dtype = inputDesc->GetDataType();

    int64_t typeSize = 0;
    uint64_t tilingKey = 0;

    if (dtype == ge::DT_FLOAT16) {
        typeSize = 2;
        tilingKey =
            GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT) {
        typeSize = 4;
        tilingKey =
            GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(
            context,
            "Sqrt only supports float16 and float32");

        return ge::GRAPH_FAILED;
    }

    const int64_t alignElems =
        DMA_ALIGN_BYTES / typeSize;

    const int64_t blockFactor =
        CeilAlign(
            CeilDiv(totalNum, coreNum),
            alignElems);

    const int64_t blockDim =
        (totalNum == 0)
            ? 1
            : CeilDiv(totalNum, blockFactor);

    const int64_t ubCapacityElems =
        ubSize /
        (typeSize * QUEUE_BUFFER_NUM * QUEUE_COUNT);

    const int64_t ubAlignedElems =
        FloorAlign(ubCapacityElems, alignElems);

    const int64_t ubFactor =
        (blockFactor < ubAlignedElems)
            ? blockFactor
            : ubAlignedElems;

    OP_CHECK_IF(
        blockFactor <= 0 || ubFactor <= 0,
        OP_LOGE(context, "Invalid Sqrt tiling factors"),
        return ge::GRAPH_FAILED);

    SqrtTilingData* tiling =
        context->GetTilingData<SqrtTilingData>();

    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(
        static_cast<uint32_t>(blockDim));

    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSqrt(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SqrtCompileInfo {};

IMPL_OP_OPTILING(Sqrt)
    .Tiling(SqrtTilingFunc)
    .TilingParse<SqrtCompileInfo>(TilingParseForSqrt);

} // namespace optiling