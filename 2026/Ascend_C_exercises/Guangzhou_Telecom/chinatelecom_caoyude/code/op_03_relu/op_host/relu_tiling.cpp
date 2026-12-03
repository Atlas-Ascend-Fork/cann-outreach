/*!
 * \file relu_tiling.cpp
 * \brief Relu 算子 Tiling 实现
 */

#include <cstdint>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/relu_tiling_data.h"
#include "../op_kernel/relu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
// 小张量按每核约 8 KiB 分配，避免 float16 与 float32 使用相同核数。
constexpr int64_t TARGET_BYTES_PER_CORE = 8192;
constexpr int64_t DATA_BLOCK_BYTES = 32;
// 一个输入缓冲、一个输出缓冲，只使用一半 UB，与 kernel 的单缓冲一致。
constexpr int64_t UB_BUFFER_FACTOR = 4;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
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

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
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

    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto* inputDesc = context->GetInputDesc(0);
    const auto* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Relu only supports float32 and float16"), return ge::GRAPH_FAILED);

    const int64_t typeSize = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t alignNum = DATA_BLOCK_BYTES / typeSize;
    const int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "Invalid input shape"), return ge::GRAPH_FAILED);
    const int64_t ubCapacity = FloorAlign(static_cast<int64_t>(ubSize) / (UB_BUFFER_FACTOR * typeSize), alignNum);
    OP_CHECK_IF(ubCapacity == 0, OP_LOGE(context, "UB is too small"), return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;
    int64_t blockDim = 1;
    if (totalNum == 0) {
        tiling->blockFactor = alignNum;
        tiling->ubFactor = alignNum;
    } else {
        const int64_t targetElements = TARGET_BYTES_PER_CORE / typeSize;
        const int64_t wantedCores = CeilDiv(totalNum, targetElements);
        blockDim = (wantedCores < coreNum) ? wantedCores : coreNum;
        tiling->blockFactor = CeilAlign(CeilDiv(totalNum, blockDim), alignNum);
        // 对齐可能减少实际需要的核数，避免启动空核。
        blockDim = CeilDiv(totalNum, tiling->blockFactor);
        tiling->ubFactor = (tiling->blockFactor < ubCapacity) ? tiling->blockFactor : ubCapacity;
    }

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->GetRawTilingData()->SetDataSize(sizeof(ReluTilingData));
    // 保持模板原有的 tilingKey 分派逻辑。
    uint64_t tilingKey;
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu).Tiling(ReluTilingFunc).TilingParse<ReluCompileInfo>(TilingParseForRelu);

} // namespace optiling
