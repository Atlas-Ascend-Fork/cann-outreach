/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;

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

static inline int64_t GeluCeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

static inline int64_t GeluCeilAlign(int64_t a, int64_t b)
{
    return GeluCeilDiv(a, b) * b;
}

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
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

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    // 输入 shape 逐维相乘得到总元素数
    const gert::Shape& storageShape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < storageShape.GetDimNum(); i++) {
        totalNum *= storageShape.GetDim(i);
    }

    GeluTilingData* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 按 dtype 确定计算路径对应的单元素 UB 开销
    ge::DataType dtype = inputDesc->GetDataType();
    bool isHalfLike = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    int64_t bytesPerElem = isHalfLike ? GELU_UB_BYTES_FP16 : GELU_UB_BYTES_FP32;

    // 每核处理量：尽量均分并向上对齐，减少尾块
    int64_t blockFactor = GELU_ALIGN_NUM;
    if (totalNum > GELU_ALIGN_NUM) {
        blockFactor = GeluCeilAlign(GeluCeilDiv(totalNum, coreNum), GELU_ALIGN_NUM);
    }
    int64_t blockDim = GeluCeilDiv(totalNum, blockFactor);
    if (blockDim < 1) {
        blockDim = 1;
    }

    // 单次 UB 处理量：受 UB 预算、每核处理量与上限约束
    int64_t ubBudget = (static_cast<int64_t>(ubSize) - GELU_UB_RESERVED) / bytesPerElem;
    int64_t ubFactor = blockFactor;
    if (ubBudget < ubFactor) {
        ubFactor = ubBudget;
    }
    if (ubFactor > GELU_MAX_UB_TILE) {
        ubFactor = GELU_MAX_UB_TILE;
    }
    ubFactor = ubFactor - ubFactor % GELU_ALIGN_NUM;
    if (ubFactor < 1) {
        ubFactor = GELU_ALIGN_NUM;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey：fp16/bf16 -> half 实例，其余 -> float 实例
    uint64_t tilingKey;
    if (isHalfLike) {
        tilingKey = GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
