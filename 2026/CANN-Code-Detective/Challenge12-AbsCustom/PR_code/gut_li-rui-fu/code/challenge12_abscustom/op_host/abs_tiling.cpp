/*!
 * \file abs_tiling.cpp
 * \brief Abs 算子 Tiling 实现
 */

#include <algorithm>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/abs_tiling_data.h"
#include "../op_kernel/abs_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t WORKSPACE_NUM = 1;
// 每个核目标处理的元素数。小 shape 下按此值均分数据：既不要少开核（搬不完数据），
// 也不要多开核（超过实际并发 AI Vector Core 数会退化为多波调度）。
// (8,2048)=16384 元素 -> 8 个 block，实测最优。
constexpr int64_t ELEMS_PER_CORE = 2048;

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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "Abs: unsupported dtype %d", static_cast<int32_t>(dataType)), return ge::GRAPH_FAILED);

    totalNum = inputShapeX.GetShapeSize();
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
{
    // 1. 平台信息
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. shape / dtype 信息
    int64_t totalNum = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3. workspace
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    AbsTilingData* tiling = context->GetTilingData<AbsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 空 tensor：直接返回，kernel 侧不做事
    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        uint64_t tilingKey = (dataType == ge::DT_FLOAT) ?
            GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_1) : GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_0);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    const int64_t elemBytes = (dataType == ge::DT_FLOAT) ? 4 : 2;
    const int64_t ubBlockSize = static_cast<int64_t>(GetUbBlockSize(context));  // 32B
    const int64_t elemPerBlock = ubBlockSize / elemBytes;                       // 32B 对齐元素数

    // 4. 多核切分：按每核目标元素数确定开核数，blockFactor 按 32B 对齐
    int64_t usedCoreNum = CeilDiv(totalNum, ELEMS_PER_CORE);
    usedCoreNum = std::min(usedCoreNum, coreNum);
    usedCoreNum = std::max<int64_t>(usedCoreNum, 1);

    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), elemPerBlock);
    int64_t blockNum = CeilDiv(totalNum, blockFactor);
    OP_CHECK_IF(blockNum > coreNum, OP_LOGE(context, "blockNum exceeds coreNum"), return ge::GRAPH_FAILED);

    // 5. UB 切分：输入/输出各 BUFFER_NUM 份，尽量一次搬完整个 block
    constexpr int64_t BUFFER_NUM = 2;
    int64_t ubCapacity = FloorDiv(static_cast<int64_t>(ubSize), BUFFER_NUM * elemBytes * 2);
    ubCapacity = FloorAlign(ubCapacity, elemPerBlock);
    ubCapacity = std::max<int64_t>(ubCapacity, elemPerBlock);
    int64_t ubFactor = std::min(blockFactor, ubCapacity);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    // 6. 根据输入 dtype 选择 kernel 模板（0: half, 1: float）
    uint64_t tilingKey = (dataType == ge::DT_FLOAT) ?
        GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_1) : GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs).Tiling(AbsTilingFunc).TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling
