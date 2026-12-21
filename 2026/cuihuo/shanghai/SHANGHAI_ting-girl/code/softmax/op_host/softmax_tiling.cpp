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
constexpr int64_t UB_RESERVE_BYTES = 8192;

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

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& inShape = inputShapePtr->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(inShape.GetDimNum());

    int64_t totalNum = 1;
    for (int64_t i = 0; i < rank; ++i) {
        totalNum *= inShape.GetDim(i);
    }
    if (totalNum <= 0) {
        totalNum = 1;
    }

    int64_t dim = -1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetInt(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    if (rank > 0) {
        if (dim < 0) {
            dim += rank;
        }
        if (dim < 0 || dim >= rank) {
            dim = rank - 1;
        }
    } else {
        dim = 0;
    }

    int64_t outer = 1;
    int64_t inner = 1;
    int64_t stride = 1;
    if (rank > 0) {
        inner = inShape.GetDim(dim);
        for (int64_t i = 0; i < dim; ++i) {
            outer *= inShape.GetDim(i);
        }
        for (int64_t i = dim + 1; i < rank; ++i) {
            stride *= inShape.GetDim(i);
        }
    } else {
        inner = totalNum;
    }
    if (inner <= 0) {
        inner = totalNum;
    }
    if (outer <= 0) {
        outer = 1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int64_t elemSize = 4;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        elemSize = 2;
    }

    // 缓冲：输入/输出队列各 BUFFER_NUM 份 T 缓冲 + 3 份 float 缓冲；按 UB 容量确定单次处理元素数
    constexpr int64_t QUEUE_BUFFER_NUM = 2;
    int64_t ubFactor = 0;
    const int64_t perElem = 2 * QUEUE_BUFFER_NUM * elemSize + 3 * static_cast<int64_t>(sizeof(float));
    if (static_cast<int64_t>(ubSize) > UB_RESERVE_BYTES) {
        ubFactor = (static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES) / perElem;
    } else {
        ubFactor = 1;
    }
    if (stride > 1) {
        if (ubFactor > stride) {
            ubFactor = stride;
        }
    } else {
        if (ubFactor > inner) {
            ubFactor = inner;
        }
    }
    if (ubFactor < 1) {
        ubFactor = 1;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = totalNum;
    tiling->ubFactor = ubFactor;
    tiling->inner = inner;
    tiling->outer = outer;
    tiling->stride = stride;
    tiling->blockStart = 0;

    context->SetBlockDim(1);

    uint64_t tilingKey;
    if (inputDesc != nullptr && inputDesc->GetDataType() == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (inputDesc != nullptr && inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    } else {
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