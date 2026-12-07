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
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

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
    // TODO: 实现 Tiling 逻辑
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
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t dtypeSize = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) ? 2 : 4;

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = xShape->GetStorageShape().GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }

    LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;

    if (totalNum == 0) {
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
    } else {
        constexpr int64_t MIN_PER_CORE = 1024;
        constexpr int64_t ALIGN_ELEM = 256;
        int64_t usedCore = CeilDiv(totalNum, MIN_PER_CORE);
        if (usedCore > coreNum) {
            usedCore = coreNum;
        }
        if (usedCore < 1) {
            usedCore = 1;
        }
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCore), ALIGN_ELEM);
        usedCore = CeilDiv(totalNum, blockFactor);

        // 队列: 3 条 * BUFFER_NUM(2) * dtypeSize; 临时: fp16 走 3 个 float, fp32 走 1 个
        int64_t queueBytes = 2 * 3 * dtypeSize;
        int64_t tempBytes = (dtypeSize == 2) ? 3 * 4 : dtypeSize;
        int64_t perElemBytes = queueBytes + tempBytes;
        int64_t availUb = static_cast<int64_t>(ubSize) > 1024 ? static_cast<int64_t>(ubSize) - 1024 : static_cast<int64_t>(ubSize);
        int64_t ubFactor = FloorAlign(availUb / perElemBytes, ALIGN_ELEM);
        if (ubFactor < ALIGN_ELEM) {
            ubFactor = ALIGN_ELEM;
        }
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;
        }

        tiling->blockFactor = blockFactor;
        tiling->ubFactor = ubFactor;
        context->SetBlockDim(usedCore);
    }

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