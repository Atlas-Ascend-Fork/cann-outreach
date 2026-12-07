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

    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto shape = EnsureNotScalar(inputShape->GetStorageShape());
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    const auto* attrs = context->GetAttrs();
    const int64_t* axis = attrs ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    int64_t dim = axis ? *axis : -1;
    if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(dim < 0 || dim >= rank, OP_LOGE(context, "invalid dim"), return ge::GRAPH_FAILED);

    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outer *= shape.GetDim(i);
    }
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= shape.GetDim(i);
    }
    tiling->axisSize = shape.GetDim(dim);
    tiling->innerSize = inner;
    tiling->totalNum = tiling->axisSize > 0 ? outer * inner : 0;
    const int64_t slices = tiling->totalNum;
    // Scalar GM stores from different cores must not share an output cache line.
    // Aligned inner stripes can be partitioned directly. Otherwise group whole
    // outer slabs until each slab group starts at a 256-byte aligned boundary.
    constexpr int64_t ALIGN_ELEMENTS = 128;
    int64_t sliceAlignment = ALIGN_ELEMENTS;
    if (inner % ALIGN_ELEMENTS != 0) {
        const int64_t slabElements = (tiling->axisSize % ALIGN_ELEMENTS) * (inner % ALIGN_ELEMENTS);
        int64_t slabs = 1;
        while ((slabs * slabElements) % ALIGN_ELEMENTS != 0) {
            slabs *= 2;
        }
        sliceAlignment = slabs * inner;
    }
    const int64_t groups = slices > 0 ? (slices + sliceAlignment - 1) / sliceAlignment : 0;
    const int64_t blocks = groups == 0 ? 1 : (groups < coreNum ? groups : coreNum);
    tiling->blockFactor = groups > 0 ? ((groups + blocks - 1) / blocks) * sliceAlignment : 1;
    context->SetBlockDim(static_cast<uint32_t>(blocks));

    const auto dtype = inputDesc->GetDataType();
    uint64_t tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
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
