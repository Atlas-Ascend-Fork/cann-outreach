/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include <algorithm>
#include <cstdint>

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
constexpr int64_t FP32_SIZE = 4;
constexpr int64_t FP16_SIZE = 2;
constexpr int64_t UB_BLOCK_SIZE = 32;
constexpr int64_t UB_RESERVED_SIZE = 4096;
constexpr int64_t QUEUE_NUM = 4;   // x/min/max/y 四个队列
constexpr int64_t BUFFER_NUM = 2;  // 双缓冲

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

    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto minShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, minShape);
    auto maxShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxShape);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const int64_t totalNum = xShape->GetShape().GetShapeSize();
    const int64_t minNum = minShape->GetShape().GetShapeSize();
    const int64_t maxNum = maxShape->GetShape().GetShapeSize();

    const ge::DataType dtype = inputDesc->GetDataType();
    const bool isFp16 = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    const int64_t typeSize = isFp16 ? FP16_SIZE : FP32_SIZE;
    // UB 搬运/计算按 32B 对齐，计算对应的元素对齐粒度
    const int64_t alignElems = UB_BLOCK_SIZE / typeSize;

    // 每次 UB 循环处理的元素数：四类 buffer * 双缓冲，留出系统预留空间
    int64_t usableUbSize = static_cast<int64_t>(ubSize) - UB_RESERVED_SIZE;
    if (usableUbSize <= 0) {
        usableUbSize = static_cast<int64_t>(ubSize);
    }
    int64_t ubFactor = FloorAlign(usableUbSize / (QUEUE_NUM * BUFFER_NUM * typeSize), alignElems);
    if (ubFactor < alignElems) {
        ubFactor = alignElems;
    }

    // 分核：每个核至少处理一个 UB 块
    int64_t blockDim = 1;
    if (totalNum > 0) {
        blockDim = std::max<int64_t>(1, std::min(coreNum, CeilDiv(totalNum, ubFactor)));
    }
    // 每核处理元素数按 32B 对齐，便于 GM 起始地址对齐
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockDim), alignElems);

    // 元素数为 1 的 min/max 按标量广播处理；标志位打包在 ubFactor 的低 2 位
    // （ubFactor 按 32B 对齐，最低位必为 0，不会破坏原有语义）
    const int64_t scalarFlag = ((minNum == 1) ? 1 : 0) | ((maxNum == 1) ? 2 : 0);

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor | scalarFlag;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (isFp16) {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling