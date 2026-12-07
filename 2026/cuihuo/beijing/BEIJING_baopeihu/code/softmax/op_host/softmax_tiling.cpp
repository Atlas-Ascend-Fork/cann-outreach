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
constexpr int64_t CACHELINE_BYTES = 512;

static inline int64_t Gcd(int64_t a, int64_t b)
{
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return (a > 0) ? a : 1;
}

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
    const gert::Shape& shape = inputShapePtr->GetStorageShape();

    int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    int64_t dim = -1;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }

    int64_t outerDim = 1;
    int64_t axisLen = 1;
    int64_t innerDim = 1;
    if (rank > 0) {
        if (dim < 0) {
            dim += rank;
        }
        OP_CHECK_IF(
            dim < 0 || dim >= rank,
            OP_LOGE(context, "softmax dim %ld is out of range for rank %ld", dim, rank),
            return ge::GRAPH_FAILED);
        axisLen = shape.GetDim(dim);
        for (int64_t i = 0; i < dim; ++i) {
            outerDim *= shape.GetDim(i);
        }
        for (int64_t i = dim + 1; i < rank; ++i) {
            innerDim *= shape.GetDim(i);
        }
    }

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    int64_t elemBytes = (dataType == ge::DT_FLOAT) ? 4 : 2;

    int64_t vecNum = outerDim * innerDim;
    int64_t blockDim = coreNum;
    if (innerDim > 1) {
        // 非尾轴场景按元素标量搬移，不同核写同一 cacheline 会互相覆盖，单核串行处理
        blockDim = 1;
    } else if (vecNum < blockDim) {
        blockDim = vecNum;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }

    int64_t blockFactor = 1;
    if (vecNum > 0) {
        blockFactor = CeilDiv(vecNum, blockDim);
        if (innerDim == 1) {
            // 让每个核的写起始地址按 cacheline 对齐，避免相邻核写同一行导致数据踩踏
            int64_t rowBytes = axisLen * elemBytes;
            int64_t rowsPerLine = CACHELINE_BYTES / Gcd(rowBytes, CACHELINE_BYTES);
            blockFactor = CeilAlign(blockFactor, rowsPerLine);
        }
    }

    tiling->totalNum = vecNum * axisLen;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = axisLen;
    tiling->axisLen = axisLen;
    tiling->innerDim = innerDim;
    tiling->outerDim = outerDim;
    tiling->vecNum = vecNum;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    tiling->isBf16 = (dataType == ge::DT_BF16) ? 1 : 0;

    uint64_t tilingKey;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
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
