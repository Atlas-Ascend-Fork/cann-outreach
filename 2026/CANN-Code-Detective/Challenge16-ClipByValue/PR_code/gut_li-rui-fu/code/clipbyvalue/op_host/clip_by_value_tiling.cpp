/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include <algorithm>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t HALF_TYPE_SIZE = 2;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// 每个 AIV 核至少承载的元素数，用于抑制小 shape 下的核调度开销
constexpr int64_t MIN_ELEMS_PER_CORE = 4096;
// UB 按 32B 对齐；每个核内使用 3 个输入队列 + 1 个输出队列，均为 double buffer。
constexpr int64_t UB_BLOCK_SIZE = 32;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t IO_QUEUE_NUM = 4;
// 预留部分 UB 给框架及其他开销，避免 InitBuffer 越界。
constexpr int64_t UB_RESERVED_BYTES = 32 * 1024;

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

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0U;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 根据输入 dtype 选择 tilingKey（0: fp16/bf16, 1: fp32）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    const bool isHalf = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    context->SetTilingKey(
        isHalf ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));

    const gert::StorageShape* xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const int64_t totalNum = xShapePtr->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "invalid total num: %ld", totalNum), return ge::GRAPH_FAILED);

    const int64_t typeSize = isHalf ? HALF_TYPE_SIZE : TYPE_SIZE;
    const int64_t alignNum = UB_BLOCK_SIZE / typeSize;

    // 小 shape 下 AIV 块调度开销远大于计算量，按“每核最少元素数”限制参与计算的核数；
    // 大 shape 时自然放大到平台全部 AIV 核。
    const int64_t tunedCoreNum = std::min(std::max<int64_t>(CeilDiv(totalNum, MIN_ELEMS_PER_CORE), 1), coreNum);
    coreNum = tunedCoreNum;

    // 多核切分：小 shape 用单核，避免调度开销；大 shape 均分到所有 AIV 核。
    int64_t blockFactor = 0;
    if (totalNum <= MIN_SPLIT_THRESHOLD) {
        blockFactor = CeilAlign(std::max<int64_t>(totalNum, alignNum), alignNum);
    } else {
        blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignNum);
    }
    OP_CHECK_IF(blockFactor <= 0, OP_LOGE(context, "blockFactor is 0"), return ge::GRAPH_FAILED);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }

    // 核内 UB 切分：每次处理 ubFactor 个元素，需容纳 4 个队列 * double buffer。
    const int64_t usableUbSize = (static_cast<int64_t>(ubSize) > UB_RESERVED_BYTES)
                                     ? (static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES)
                                     : (static_cast<int64_t>(ubSize) / 2);
    const int64_t perElementBytes = IO_QUEUE_NUM * BUFFER_NUM * typeSize;
    int64_t ubFactor = FloorAlign(usableUbSize / perElementBytes, alignNum);
    ubFactor = std::max<int64_t>(ubFactor, alignNum);
    ubFactor = std::min<int64_t>(ubFactor, blockFactor);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
