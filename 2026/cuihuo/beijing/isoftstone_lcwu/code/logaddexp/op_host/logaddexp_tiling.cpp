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
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t BLOCK_SIZE = 32;
// UB 中同时存活的 buffer 份数：x/y/z 各 double buffer(2*3)，中间量原地复用
constexpr int64_t BUFFER_UNITS = 6;
// 小 shape 下避免启核过多导致调度开销占比过高
constexpr int64_t MIN_ELEMS_PER_CORE = 4096;
// UB 可用比例（预留余量）
constexpr int64_t UB_MARGIN_NUM = 15;
constexpr int64_t UB_MARGIN_DEN = 16;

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

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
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

    LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    const int64_t typeSize = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) ? 2 : TYPE_SIZE;
    const int64_t alignNum = BLOCK_SIZE / typeSize;

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = xShape->GetStorageShape().GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }

    int64_t blockFactor = 1;
    int64_t ubFactor = alignNum;
    int64_t blockDim = 1;
    if (totalNum > 0) {
        int64_t coreNumUse = coreNum > 0 ? coreNum : 1;
        const int64_t coresByWork = CeilDiv(totalNum, MIN_ELEMS_PER_CORE);
        if (coresByWork < coreNumUse) {
            coreNumUse = coresByWork > 0 ? coresByWork : 1;
        }
        // 每核处理量按 32B 对齐，保证各核 GM 起始地址对齐
        blockFactor = CeilAlign(CeilDiv(totalNum, coreNumUse), alignNum);
        if (blockFactor <= 0) {
            blockFactor = alignNum;
        }
        blockDim = CeilDiv(totalNum, blockFactor);
        if (blockDim < 1) {
            blockDim = 1;
        }
        if (blockDim > coreNumUse) {
            blockDim = coreNumUse;
        }
        // 单次 UB 处理量受 UB 容量约束（预留 1/16 余量），同时不超过单核处理量
        int64_t ubFactorMax = FloorAlign(
            static_cast<int64_t>(ubSize) * UB_MARGIN_NUM / UB_MARGIN_DEN / (BUFFER_UNITS * typeSize), alignNum);
        if (ubFactorMax < alignNum) {
            ubFactorMax = alignNum;
        }
        ubFactor = blockFactor < ubFactorMax ? blockFactor : ubFactorMax;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling