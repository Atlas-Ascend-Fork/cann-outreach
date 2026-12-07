/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 */

#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;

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

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const auto shape = EnsureNotScalar(inputShape->GetStorageShape());
    const int64_t rank = shape.GetDimNum();
    const auto* attrs = context->GetAttrs();
    const auto* dim = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    int64_t axis = dim == nullptr ? -1 : *dim;
    if (axis < 0) {
        axis += rank;
    }
    OP_CHECK_IF(axis < 0 || axis >= rank, OP_LOGE(context, "dim is out of range"), return ge::GRAPH_FAILED);

    uint64_t tilingKey;
    int64_t elementBytes = 2;
    switch (inputDesc->GetDataType()) {
        case ge::DT_FLOAT16:
            tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
            break;
        case ge::DT_FLOAT:
            tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
            elementBytes = sizeof(float);
            break;
        case ge::DT_BF16:
            tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
            break;
        default:
            return ge::GRAPH_FAILED;
    }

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

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const int64_t total = shape.GetShapeSize();
    OP_CHECK_IF(total < 0, OP_LOGE(context, "Invalid input shape"), return ge::GRAPH_FAILED);
    tiling->totalNum = total;
    tiling->axisLength = shape.GetDim(axis);
    tiling->innerSize = 1;
    tiling->blockFactor = 1;
    tiling->ubFactor = 0;
    int64_t blockDim = 1;
    if (total != 0) {
        for (int64_t i = axis + 1; i < rank; ++i) {
            tiling->innerSize *= shape.GetDim(i);
        }

        const bool contiguous = tiling->innerSize == 1;
        const int64_t burstElements = NsSoftmax::kUbBlockBytes / elementBytes;
        tiling->ubFactor = contiguous
            ? CeilAlign(std::min(tiling->axisLength, NsSoftmax::kRowTile), burstElements)
            : NsSoftmax::kColumnTile;
        const uint64_t requiredUb = tiling->ubFactor * (2 * elementBytes + (contiguous ? 2 : 3) * sizeof(float))
            + (contiguous ? NsSoftmax::kUbBlockBytes : 0);
        OP_CHECK_IF(ubSize < requiredUb, OP_LOGE(context, "Insufficient UB space"), return ge::GRAPH_FAILED);

        const int64_t outerSize = total / tiling->axisLength / tiling->innerSize;
        const int64_t workUnits = outerSize * CeilDiv(tiling->innerSize, tiling->ubFactor);
        tiling->blockFactor = CeilDiv(workUnits, coreNum);
        blockDim = CeilDiv(workUnits, tiling->blockFactor);
    }

    context->GetRawTilingData()->SetDataSize(sizeof(SoftmaxTilingData));
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
