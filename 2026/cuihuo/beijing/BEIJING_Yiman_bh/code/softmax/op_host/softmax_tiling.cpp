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
constexpr int64_t LANE_GROUP_SIZE = 64;      // 与 kernel 中 LANE_GROUP 保持一致
constexpr int64_t MAX_ROWS_PER_CHUNK = 2048; // 非最后一维单次搬运的最大行数
constexpr int64_t TILING_BUDGET_NUM = 3;     // UB 预算占比分子
constexpr int64_t TILING_BUDGET_DEN = 4;     // UB 预算占比分母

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

static inline int64_t MinInt64(int64_t a, int64_t b)
{
    return a < b ? a : b;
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
    *tiling = SoftmaxTilingData();

    // 根据输入 dtype 选择 tilingKey 与元素字节数
    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    uint64_t tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    int64_t typeSize = 2;
    if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
        typeSize = 4;
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
        typeSize = 2;
    }
    context->SetTilingKey(tilingKey);

    // 输入 shape 与 dim 属性
    const gert::StorageShape* xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& shape = xShapePtr->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    int64_t dim = -1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    if (rank == 0) {
        dim = 0;
    } else {
        if (dim < 0) {
            dim += rank;
        }
        OP_CHECK_IF(
            dim < 0 || dim >= rank, OP_LOGE(context, "invalid dim %ld for rank %ld", dim, rank),
            return ge::GRAPH_FAILED);
    }

    int64_t outer = 1;
    int64_t dimSize = 1;
    int64_t inner = 1;
    if (rank > 0) {
        dimSize = shape.GetDim(dim);
        for (int64_t i = 0; i < dim; ++i) {
            outer *= shape.GetDim(i);
        }
        for (int64_t i = dim + 1; i < rank; ++i) {
            inner *= shape.GetDim(i);
        }
    }
    const int64_t totalNum = outer * dimSize * inner;

    if (totalNum <= 0) {
        tiling->outerSize = 0;
        tiling->dimSize = 0;
        tiling->innerSize = 0;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    const int64_t budget = static_cast<int64_t>(ubSize) * TILING_BUDGET_NUM / TILING_BUDGET_DEN;
    const int64_t perElem = 2 * typeSize + 5; // 输入/输出队列 + float 中转 + reduce 工作区
    int64_t blockDim = 1;
    int64_t blockFactor = 1;
    int64_t ubFactor = 1;

    if (inner == 1) {
        // 最后一维：按行切分到各核
        blockDim = MinInt64(coreNum, outer);
        if (blockDim < 1) {
            blockDim = 1;
        }
        blockFactor = (outer + blockDim - 1) / blockDim;
        ubFactor = budget / perElem;
        if (ubFactor < 1) {
            ubFactor = 1;
        }
        if (ubFactor > dimSize) {
            ubFactor = dimSize;
        }
    } else if (inner >= LANE_GROUP_SIZE) {
        // 非最后一维：按 (outer, lane 分组) 切分到各核
        const int64_t groupsPerOuter = (inner + LANE_GROUP_SIZE - 1) / LANE_GROUP_SIZE;
        const int64_t totalGroups = outer * groupsPerOuter;
        blockDim = MinInt64(coreNum, totalGroups);
        if (blockDim < 1) {
            blockDim = 1;
        }
        blockFactor = (totalGroups + blockDim - 1) / blockDim;
        const int64_t perRow = LANE_GROUP_SIZE * perElem + 64;
        ubFactor = budget / perRow;
        if (ubFactor < 1) {
            ubFactor = 1;
        }
        if (ubFactor > dimSize) {
            ubFactor = dimSize;
        }
        if (ubFactor > MAX_ROWS_PER_CHUNK) {
            ubFactor = MAX_ROWS_PER_CHUNK;
        }
    } else {
        // 非最后一维且 inner 不足一个分组：按 outer 切分到各核，逐行搬运
        blockDim = MinInt64(coreNum, outer);
        if (blockDim < 1) {
            blockDim = 1;
        }
        blockFactor = (outer + blockDim - 1) / blockDim;
        ubFactor = inner;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->outerSize = outer;
    tiling->dimSize = dimSize;
    tiling->innerSize = inner;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
