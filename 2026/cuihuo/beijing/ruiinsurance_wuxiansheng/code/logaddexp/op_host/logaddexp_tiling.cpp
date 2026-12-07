/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

// 系统级 workspace 不需要使用
constexpr size_t WS_SYS_SIZE = 0U;
// 两路输入 + 一路输出，均采用双缓冲
constexpr int64_t INPUT_NUM = 2;
constexpr int64_t OUTPUT_NUM = 1;
constexpr int64_t BUFFER_NUM = 2;
// UB 容量不能按上限吃满，预留少量给框架内部使用
constexpr int64_t UB_RESERVE_BYTES = 1024;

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

// dtype 白名单校验：typeSize 与 tilingKey 必须同源，避免两处映射脱节
static bool GetDtypeSizeAndKey(ge::DataType dtype, int64_t& typeSize, uint64_t& tilingKey)
{
    switch (dtype) {
        case ge::DT_FLOAT:
            typeSize = 4;
            tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1);
            return true;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            typeSize = 2;
            tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_0);
            return true;
        default:
            return false;
    }
}

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // dtype 决定 tilingKey 与类型字节数；两路输入 dtype 必须一致
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto input1Desc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, input1Desc);
    ge::DataType inputDtype = inputDesc->GetDataType();
    OP_CHECK_IF(input1Desc->GetDataType() != inputDtype,
                OP_LOGE(context, "dtype of two inputs must be the same"), return ge::GRAPH_FAILED);

    int64_t typeSize = 0;
    uint64_t tilingKey = 0;
    OP_CHECK_IF(!GetDtypeSizeAndKey(inputDtype, typeSize, tilingKey),
                OP_LOGE(context, "unsupported dtype, only support fp16/bf16/fp32"),
                return ge::GRAPH_FAILED);

    // 以输出 shape 为准：即使 infer shape 支持广播，输出也必须被完整写出
    const gert::StorageShape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    int64_t totalNum = outputShape->GetStorageShape().GetShapeSize();

    context->SetTilingKey(tilingKey);

    // 空 tensor 早退，避免进入兜底分支产生歧义参数
    if (totalNum == 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    // 32 字节对齐的元素数，保证除最后一块外的 GM 起始地址与搬运长度都按块对齐
    int64_t alignNum = static_cast<int64_t>(GetUbBlockSize(context)) / typeSize;
    OP_CHECK_IF(alignNum <= 0, OP_LOGE(context, "alignNum is %ld", alignNum), return ge::GRAPH_FAILED);

    // 多核切分：blockFactor 为每核处理元素数并向上对齐，末核不足时由 kernel 的 min 保护
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignNum);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);

    // UB 切分：两路输入 + 一路输出均双缓冲，中间结果原地复用输入 Tensor，共 6 份
    constexpr int64_t bufferNum = (INPUT_NUM + OUTPUT_NUM) * BUFFER_NUM;
    int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES;
    OP_CHECK_IF(ubBudget < typeSize * bufferNum, OP_LOGE(context, "ubSize is too small"), return ge::GRAPH_FAILED);
    int64_t ubMax = FloorAlign(ubBudget / (typeSize * bufferNum), alignNum);
    OP_CHECK_IF(ubMax <= 0, OP_LOGE(context, "ubMax is %ld", ubMax), return ge::GRAPH_FAILED);

    // 每核数据尽量均分成整数块，避免末尾出现只有几个元素的畸形小块
    int64_t ubFactor = std::min(ubMax, blockFactor);
    if (ubFactor < blockFactor) {
        int64_t tileCount = CeilDiv(blockFactor, ubMax);
        ubFactor = CeilAlign(CeilDiv(blockFactor, tileCount), alignNum);
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling
