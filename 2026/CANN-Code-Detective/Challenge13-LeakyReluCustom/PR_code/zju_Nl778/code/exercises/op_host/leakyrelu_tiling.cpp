/*!
 * \file leakyrelu_tiling.cpp
 * \brief Leakyrelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t ALIGN_ELEMS = 128;
constexpr int64_t BUFFER_NUM_HOST = 2;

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

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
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

    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    float negativeSlope = 0.01f;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* slopePtr = attrs->GetAttrPointer<float>(0);
        if (slopePtr != nullptr) {
            negativeSlope = *slopePtr;
        }
    }
    tiling->negativeSlope = negativeSlope;
    tiling->reserved = 0U;

    const bool isHalf = (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16);
    const int64_t elemSize = isHalf ? 2 : 4;
    const int64_t totalNum = EnsureNotScalar(inputShape->GetStorageShape()).GetShapeSize();

    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = ALIGN_ELEMS;
        context->SetBlockDim(1);
    } else {
        const int64_t totalBlocks = CeilDiv(totalNum, ALIGN_ELEMS);
        const int64_t usedCoreNum = (totalBlocks < coreNum) ? totalBlocks : coreNum;
        const int64_t blockFactor = CeilDiv(totalBlocks, usedCoreNum) * ALIGN_ELEMS;
        const int64_t realBlockDim = CeilDiv(totalNum, blockFactor);

        // inQueueX (2) + outQueueY (2) + fp32 compute TBufs (zero/pos/neg + xF when half)
        const int64_t bytesPerElem = isHalf ? (2 * BUFFER_NUM_HOST * elemSize + 4 * 4) : ((2 * BUFFER_NUM_HOST + 3) * elemSize);
        const int64_t ubBudget = static_cast<int64_t>(ubSize) / 2;
        int64_t maxUbElems = FloorAlign(ubBudget / bytesPerElem, ALIGN_ELEMS);
        if (maxUbElems < ALIGN_ELEMS) {
            maxUbElems = ALIGN_ELEMS;
        }
        const int64_t alignedBlock = CeilAlign(blockFactor, ALIGN_ELEMS);
        const int64_t ubFactor = (alignedBlock < maxUbElems) ? alignedBlock : maxUbElems;

        tiling->totalNum = totalNum;
        tiling->blockFactor = blockFactor;
        tiling->ubFactor = ubFactor;
        context->SetBlockDim(static_cast<uint32_t>(realBlockDim));
    }

    uint64_t tilingKey = isHalf
        ? GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling
