/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现（参考 relu tiling 范式）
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
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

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

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
    // 阶段1：平台信息（UB 大小、AIV 核数）
    uint64_t ubSize;
    int64_t coreNum;
    // TODO 考生自行补齐
    // ==========【TODO1】调用工具函数拿到平台信息：ubSize、coreNum ==========
    auto ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);

    // ==========【TODO2】获取输入张量总元素数量 totalNum ==========
    // 取第0号输入x的shape，计算总元素数目
    const gert::StorageShape* inShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    int64_t totalNum = inShape->GetOriginShape().GetShapeSize();

    // 输入数据类型决定元素字节数（op_def 同时注册了 float32 / float16）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t elemByte = (dtype == ge::DT_FLOAT) ? 4 : 2;
    // 32B block 对应的元素个数，用于地址/长度对齐
    int64_t blockElem = static_cast<int64_t>(GetUbBlockSize(context)) / elemByte;

    // ==========【TODO3】多核切分 blockFactor：每个核分配多少元素 ==========
    // 均分总数据给coreNum个核；CeilDiv向上取整，处理不能整除的尾核
    // 再按32B对齐，保证每个核在GM上的起始地址满足DataCopy的对齐要求
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), blockElem);

    // ==========【TODO4】计算ubFactor：UB单次最大能放多少个元素 ==========
    // UB实际占用：输入X 2份 + 输入Y 2份 + 输出Z 2份 + 临时buffer 1份 = 7份
    // 每份大小为 ubFactor * elemByte，必须整体落在UB容量内
    constexpr int64_t bufferNum = 7;
    int64_t ubMaxElem = static_cast<int64_t>(ubSize) / bufferNum / elemByte;
    int64_t ubFactor = FloorAlign(ubMaxElem, blockElem); // 对齐硬件的块大小

    // ==========【TODO5】实例化tiling结构体，给三个字段赋值 ==========
    LogaddexpTilingData* tilingData = context->GetTilingData<LogaddexpTilingData>();
    tilingData->totalNum = totalNum;
    tilingData->blockFactor = blockFactor;
    tilingData->ubFactor = ubFactor;

    // ==========【TODO6】设置启动核数量 BlockDim；workspace大小 ==========
    // 只启动真正有数据要处理的核，避免 blockFactor 对齐后尾部空闲核空转
    int64_t usedCores = CeilDiv(totalNum, blockFactor);
    usedCores = (usedCores < 1) ? 1 : usedCores;
    usedCores = (usedCores > coreNum) ? coreNum : usedCores;
    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    GetWorkspaceSize(context);       // 本算子不需要workspace，WS_SYS_SIZE=0

    // 按数据类型选择kernel模板：0->half，1->float；不设置会导致float32输入走half内核
    uint32_t schMode = (dtype == ge::DT_FLOAT) ? LOGADDEXP_TPL_SCH_MODE_1 : LOGADDEXP_TPL_SCH_MODE_0;
    ASCENDC_TPL_SEL_PARAM(context, schMode);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling