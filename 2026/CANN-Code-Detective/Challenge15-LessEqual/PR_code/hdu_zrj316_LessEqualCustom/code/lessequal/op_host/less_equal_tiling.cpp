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

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t FP16_SIZE = 2;
constexpr int64_t FP32_SIZE = 4;
constexpr int64_t HALF_SIZE = 2;
constexpr int64_t BOOL_SIZE = 1;
constexpr int64_t CMP_ALIGN_ELEMS = 256;     // kernel 中向量指令 count 的对齐粒度（元素个数）
constexpr int32_t BUFFER_NUM = 2;             // 输入 / 输出队列的 double buffer 深度
constexpr int64_t RESERVE_UB_SIZE = 8 * 1024; // 预留给 tiling 等系统数据的 UB 空间
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024; // 每个 core 至少处理的元素数，核数少于该值时不再拆分

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    // 算子只用到向量单元，kernel 按 AI Core 编号（GetBlockIdx）切分数据，因此这里取 AI Core 个数
    coreNum = ascendcPlatform.GetCoreNumAic();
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

// 根据输入 dtype 选择 tilingKey：float16 -> 模式 0（half kernel），float32 -> 模式 1（float kernel）
static uint64_t SelectTilingKey(ge::DataType dtype, int64_t& typeSize)
{
    if (dtype == ge::DT_FLOAT16) {
        typeSize = FP16_SIZE;
        return GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
    }
    typeSize = FP32_SIZE;
    return GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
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

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    int64_t totalNum = x1Shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "totalNum is %ld, should be positive", totalNum),
        return ge::GRAPH_FAILED);

    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = 0;
    uint64_t tilingKey = SelectTilingKey(dtype, typeSize);

    // 向量指令按 256 字节为一个 repeat 处理数据，kernel 中 ubFactor 与 blockFactor 均按 256 个元素对齐，
    // 这样各 core 的 GM 起始地址、单次 tiling 的 count 都是 256 字节对齐的
    int64_t alignElem = CMP_ALIGN_ELEMS;

    // 1. 多核切分：核数不超过平台核数，且每个 core 至少处理 MIN_SPLIT_THRESHOLD 个元素
    int64_t usedCoreNum = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), alignElem);

    // 2. 单核内 tiling，每个元素在 UB 中占用：
    //    2 路输入 double buffer + 常量 1 + Select 结果（均为 typeSize 字节）
    //    + 1 路 bool 输出 double buffer + Compare 位图（按每元素 1 字节预留）
    //    float 还需要一份 half 中间结果
    int64_t halfBytes = (dtype == ge::DT_FLOAT) ? HALF_SIZE : 0;
    int64_t bytesPerElem = typeSize * (2 * BUFFER_NUM + 2) + halfBytes + BOOL_SIZE * (BUFFER_NUM + 1);
    int64_t availUbSize = static_cast<int64_t>(ubSize) - RESERVE_UB_SIZE;
    OP_CHECK_IF(availUbSize < bytesPerElem * alignElem, OP_LOGE(context, "ubSize is too small"),
        return ge::GRAPH_FAILED);
    int64_t ubFactor = FloorAlign(availUbSize / bytesPerElem, alignElem);
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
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
