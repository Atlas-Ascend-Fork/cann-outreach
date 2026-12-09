/*!
 * \file tanh_tiling.cpp
 * \brief Tanh 算子 Tiling 实现
 */

#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/tanh_tiling_data.h"
#include "../op_kernel/tanh_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t ALIGN_BYTES = 32;
constexpr int64_t VEC_ALIGN_BYTES = 256;
constexpr int64_t UB_RESERVE_BYTES = 16 * 1024;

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

static ge::graphStatus TanhTilingFunc(gert::TilingContext* context)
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

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    ge::DataType dtype = inputDesc->GetDataType();
    int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();

    TanhTilingData* tiling = context->GetTilingData<TanhTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    uint64_t tilingKey = GET_TPL_TILING_KEY(TANH_TPL_SCH_MODE_1);
    int64_t elemSize = 4;
    // UB bytes per element:
    // fp32: inQueue(2*4) + outQueue(2*4) + tmpBuf(4) = 20B/elem
    // fp16: inQueue(2*2) + outQueue(2*2) + fp32Buf(4) + tmpBuf(4) = 16B/elem
    int64_t bytesPerElemUb = 20;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(TANH_TPL_SCH_MODE_0);
        elemSize = 2;
        bytesPerElemUb = 16;
    } else if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(TANH_TPL_SCH_MODE_1);
        elemSize = 4;
        bytesPerElemUb = 20;
    } else {
        OP_LOGE(context, "Unsupported dtype: %d", static_cast<int>(dtype));
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = 1;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    int64_t alignElem = ALIGN_BYTES / elemSize;
    int64_t vecAlignElem = VEC_ALIGN_BYTES / elemSize;

    // For small shapes (<=16K elements), use fewer cores to avoid high launch overhead;
    // for larger shapes, use all AIV cores.
    int64_t targetCores = coreNum;
    if (totalNum <= 16384) {
        targetCores = std::min<int64_t>(coreNum, std::max<int64_t>(1, CeilDiv(totalNum, static_cast<int64_t>(2048))));
    } else {
        targetCores = std::min<int64_t>(coreNum, std::max<int64_t>(1, CeilDiv(totalNum, alignElem)));
    }

    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, targetCores), alignElem);
    int64_t usedCores = CeilDiv(totalNum, blockFactor);

    int64_t usableUb = (ubSize > static_cast<uint64_t>(UB_RESERVE_BYTES))
                           ? static_cast<int64_t>(ubSize - UB_RESERVE_BYTES)
                           : static_cast<int64_t>(ubSize / 2);
    int64_t maxUbElem = FloorAlign(usableUb / bytesPerElemUb, vecAlignElem);
    if (maxUbElem < alignElem) {
        maxUbElem = alignElem;
    }
    // Cap ubFactor at 4096 elements for tight double-buffering pipeline
    int64_t ubFactor = std::min<int64_t>(maxUbElem, 4096);
    if (ubFactor > blockFactor) {
        ubFactor = CeilAlign(blockFactor, alignElem);
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForTanh([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct TanhCompileInfo {};

IMPL_OP_OPTILING(Tanh).Tiling(TanhTilingFunc).TilingParse<TanhCompileInfo>(TilingParseForTanh);

} // namespace optiling
