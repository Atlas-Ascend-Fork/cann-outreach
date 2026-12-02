/*!
 * \file abs_tiling.cpp
 * \brief Abs 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/abs_tiling_data.h"
#include "../op_kernel/abs_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t DMA_ALIGN_BYTES = 32;

// 对本题 16384 个元素的规模，单个 AIV 至少处理 256 个元素；
// 最终 Block 数由 GetCoreNumAiv() 决定，不在代码中写死 910B4 的核数。
constexpr int64_t MIN_ELEMS_PER_BLOCK = 256;

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform =
        platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());

    OP_CHECK_IF(
        coreNum <= 0,
        OP_LOGE(context, "AIV core number is 0"),
        return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(
        platform_ascendc::CoreMemType::UB, ubSize);

    OP_CHECK_IF(
        ubSize == 0,
        OP_LOGE(context, "UB size is 0"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;

    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo failed"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize failed"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = 0;
    uint64_t tilingKey = 0;

    if (dtype == ge::DT_FLOAT16) {
        typeSize = 2;
        tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT) {
        typeSize = 4;
        tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "Abs only supports float16 and float32");
        return ge::GRAPH_FAILED;
    }

    const int64_t totalNum =
        inputShape->GetStorageShape().GetShapeSize();

    AbsTilingData* tiling = context->GetTilingData<AbsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 空 Tensor 不需要启动多个核。
    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 32B 对齐是 DataCopy 的基本粒度。
    const int64_t alignElements = DMA_ALIGN_BYTES / typeSize;

    // 对小算子限制每个 Block 的最小工作量，避免产生过多极小任务；
    // 对本题 16384 个元素，若平台报告 64 个 AIV，则每核处理 256 个元素；
    // 910B4 的实际分片数由运行时平台信息自动决定。
    int64_t blockDim =
        (totalNum + MIN_ELEMS_PER_BLOCK - 1) / MIN_ELEMS_PER_BLOCK;
    if (blockDim > coreNum) {
        blockDim = coreNum;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }

    int64_t blockFactor =
        (totalNum + blockDim - 1) / blockDim;
    blockFactor =
        ((blockFactor + alignElements - 1) / alignElements) * alignElements;

    // 输入、输出各占一份 UB。只按 UB 的一半计算可用 tile 上限，
    // 为 Pipe 元数据及运行时保留空间。
    const uint64_t maxTileBytes = ubSize / 2;
    int64_t maxUbElements =
        static_cast<int64_t>(maxTileBytes / static_cast<uint64_t>(typeSize));
    maxUbElements =
        (maxUbElements / alignElements) * alignElements;

    OP_CHECK_IF(
        maxUbElements <= 0,
        OP_LOGE(context, "UB is too small for Abs"),
        return ge::GRAPH_FAILED);

    int64_t ubFactor =
        (blockFactor < maxUbElements) ? blockFactor : maxUbElements;

    // ubFactor 保持 32B 对齐，保证常规 DataCopy 路径。
    ubFactor = (ubFactor / alignElements) * alignElements;
    if (ubFactor <= 0) {
        OP_LOGE(context, "Invalid ubFactor");
        return ge::GRAPH_FAILED;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs)
    .Tiling(AbsTilingFunc)
    .TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling
