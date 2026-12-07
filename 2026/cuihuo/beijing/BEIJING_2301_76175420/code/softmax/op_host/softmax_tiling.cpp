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
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t UB_FACTOR_MAX = 4096;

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

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    gert::Shape shape = EnsureNotScalar(inputShape->GetStorageShape());

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);

    int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    int64_t dim = *dimPtr;
    if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(
        dim < 0 || dim >= rank,
        OP_LOGE(context, "dim %ld is invalid for rank %ld", dim, rank),
        return ge::GRAPH_FAILED);

    int64_t outer = 1;
    int64_t inner = 1;
    int64_t axis = shape.GetDim(dim);
    for (int64_t i = 0; i < dim; ++i) {
        outer *= shape.GetDim(i);
    }
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= shape.GetDim(i);
    }

    // [outer, axis, inner] 布局：inner==1 时退化为连续末轴 softmax，否则按 inner 分块处理跨步列
    int64_t totalNum = outer * axis * inner;
    tiling->totalNum = totalNum;
    tiling->rowNum = outer;
    tiling->rowLen = axis;
    tiling->inner = inner;

    int64_t blockDim = 1;
    if (totalNum <= 0) {
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        tiling->innerBlock = 1;
        tiling->taskNum = 0;
    } else if (inner == 1) {
        int64_t ubFactor = std::min<int64_t>(axis, UB_FACTOR_MAX);
        if (ubFactor <= 0) {
            ubFactor = 1;
        }
        tiling->ubFactor = ubFactor;
        tiling->innerBlock = 1;
        tiling->taskNum = outer;
        blockDim = std::min<int64_t>(coreNum, std::max<int64_t>(outer, 1));
        tiling->blockFactor = CeilDiv(outer, blockDim);
    } else {
        int64_t innerBlock = std::min<int64_t>(inner, UB_FACTOR_MAX);
        if (innerBlock <= 0) {
            innerBlock = 1;
        }
        int64_t innerBlocks = CeilDiv(inner, innerBlock);
        int64_t tasks = outer * innerBlocks;
        tiling->ubFactor = 0;
        tiling->innerBlock = innerBlock;
        tiling->taskNum = tasks;
        blockDim = std::min<int64_t>(coreNum, std::max<int64_t>(tasks, 1));
        tiling->blockFactor = CeilDiv(tasks, blockDim);
    }

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && inputDesc->GetDataType() == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (inputDesc != nullptr && inputDesc->GetDataType() == ge::DT_BF16) {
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
