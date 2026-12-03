/*!
 * \file relu_tiling.cpp
 * \brief Relu 算子 Tiling 实现
 */
 
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/relu_tiling_data.h"
#include "../op_kernel/relu_tiling_key.h"
 
namespace optiling {
 
using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
 
constexpr uint32_t WS_SYS_SIZE = 0U;
// 与 op_kernel/relu.h 中的 BUFFER_NUM 保持一致：输入/输出两个队列，各 BUFFER_NUM 块
constexpr int64_t BUFFER_NUM = 2;
 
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
 
static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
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
 
    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
 
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "Relu: only DT_FLOAT/DT_FLOAT16 are supported, dtype=%d", static_cast<int32_t>(dataType)),
        return ge::GRAPH_FAILED);
 
    // 输入 shape 逐维相乘得到总元素数
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = 1;
    const size_t dimNum = xShape->GetStorageShape().GetDimNum();
    for (size_t i = 0; i < dimNum; ++i) {
        totalNum *= xShape->GetStorageShape().GetDim(i);
    }
 
    // tilingKey 分派与 device 端 relu.cpp 的 ReluTilingKey 枚举保持一致：0=fp16, 1=fp32
    const uint64_t tilingKey = (dataType == ge::DT_FLOAT16) ? GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_0)
                                                            : GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_1);
 
    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = 1;
        context->SetBlockDim(1);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }
 
    const int64_t elemSize = (dataType == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t alignElems = 32 / elemSize;  // 32B 对齐元素数：fp16=16，fp32=8
 
    // 1. 多核切分：按 32B 对齐粒度把 totalNum 尽量均分到各核
    int64_t usedCoreNum = coreNum;
    const int64_t maxUsefulCores = CeilDiv(totalNum, alignElems);
    if (usedCoreNum > maxUsefulCores) {
        usedCoreNum = maxUsefulCores;
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    tiling->blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), alignElems);
    usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);
 
    // 2. UB 切分：输入/输出双缓冲共 BUFFER_NUM * 2 份，尾核尾部用 DataCopyPad 兜底
    const int64_t maxUbFactor = FloorAlign(
        FloorDiv(static_cast<int64_t>(ubSize) / elemSize, BUFFER_NUM * 2), alignElems);
    int64_t ubFactor = maxUbFactor;
    if (ubFactor > tiling->blockFactor) {
        ubFactor = tiling->blockFactor;
    }
    ubFactor = FloorAlign(ubFactor, alignElems);
    if (ubFactor < alignElems) {
        ubFactor = alignElems;
    }
 
    tiling->totalNum = totalNum;
    tiling->ubFactor = ubFactor;
 
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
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