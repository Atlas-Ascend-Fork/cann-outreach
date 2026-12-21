/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_BLOCK_SIZE = 32;
constexpr int64_t REPEAT_ELEMS = 64;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape) {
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

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& xShape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    int64_t rank = static_cast<int64_t>(xShape.GetDimNum());

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    int64_t dim = (dimPtr != nullptr) ? *dimPtr : -1;
    if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(
        dim < 0 || dim >= rank, OP_LOGE(context, "dim is out of range, dim=%ld, rank=%ld", dim, rank),
        return ge::GRAPH_FAILED);

    int64_t outer = 1;
    int64_t axis = 1;
    int64_t inner = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outer *= xShape.GetDim(i);
    }
    axis = xShape.GetDim(dim);
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= xShape.GetDim(i);
    }
    OP_CHECK_IF(axis <= 0, OP_LOGE(context, "softmax axis is %ld", axis), return ge::GRAPH_FAILED);

    int64_t totalNum = outer * axis * inner;
    int64_t numSlices = outer * inner;

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) ? 2 : 4;

    int64_t tBytes = CeilAlign(axis * typeSize, UB_BLOCK_SIZE);
    int64_t fBytes =
        (dtype == ge::DT_FLOAT) ? 0 : CeilAlign(axis * static_cast<int64_t>(sizeof(float)), UB_BLOCK_SIZE);
    int64_t redRepeats = CeilDiv(axis, REPEAT_ELEMS);
    int64_t tmpBytes = CeilAlign(redRepeats * 2 + 8, static_cast<int64_t>(8)) *
                           static_cast<int64_t>(sizeof(float)) + 256;
    int64_t queueBytes = (inner == 1) ? (2 * tBytes) : tBytes;
    int64_t needBytes = queueBytes + fBytes + tmpBytes + 2 * UB_BLOCK_SIZE;
    OP_CHECK_IF(
        needBytes > static_cast<int64_t>(ubSize),
        OP_LOGE(context, "UB is not enough, need %ld bytes, ubSize is %lu", needBytes, ubSize),
        return ge::GRAPH_FAILED);

    // inner > 1 时 kernel 通过标量 SetValue 写回 GM，多核写同一 Cache Line 会互相覆盖，
    // 因此固定单核处理，由 kernel 结尾统一刷新 DCache。
    int64_t blockDim = (inner > 1) ? 1 : ((numSlices < coreNum) ? numSlices : coreNum);
    if (blockDim < 1) {
        blockDim = 1;
    }
    int64_t blockFactor = CeilDiv(numSlices, blockDim);

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = axis;
    tiling->numSlices = numSlices;
    tiling->axis = axis;
    tiling->inner = inner;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    }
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