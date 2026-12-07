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
constexpr int64_t ALIGN_NUM = 16;  // 32B 对齐的元素个数（按最小元素位宽 2B 计算）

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

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const gert::Shape& shape = inputShapePtr->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    // 获取 dim 属性，缺省按最后一维处理
    int64_t dim = (rank > 0) ? (rank - 1) : 0;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    if (rank > 0) {
        if (dim < 0) {
            dim += rank;
        }
        OP_CHECK_IF((dim < 0) || (dim >= rank), OP_LOGE(context, "dim is out of range"), return ge::GRAPH_FAILED);
    } else {
        dim = 0;
    }

    // 按 [outer, axisLen, inner] 视角拆解 softmax 轴
    int64_t outer = 1;
    int64_t inner = 1;
    int64_t axisLen = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outer *= shape.GetDim(i);
    }
    if (rank > 0) {
        axisLen = shape.GetDim(dim);
    }
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= shape.GetDim(i);
    }
    OP_CHECK_IF(
        (outer < 0) || (axisLen < 0) || (inner < 0),
        OP_LOGE(context, "negative shape dim is unsupported"),
        return ge::GRAPH_FAILED);

    const int64_t rowNum = outer * inner;
    const int64_t totalNum = rowNum * axisLen;

    // 按 dtype 选择 tilingKey 并计算 UB 预算
    const ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = 2;
    uint64_t tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    if (dtype == ge::DT_FLOAT) {
        typeSize = 4;
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
    } else {
        OP_CHECK_IF(
            dtype != ge::DT_FLOAT16,
            OP_LOGE(context, "unsupported input dtype"),
            return ge::GRAPH_FAILED);
    }

    // 输入/输出各双缓冲（4 * typeSize）+ 三个 float 计算缓冲（12）
    const int64_t bytesPerElem = 4 * typeSize + 12;
    int64_t ubCapacity = static_cast<int64_t>(ubSize) * 3 / 4 / bytesPerElem;
    ubCapacity = FloorAlign(ubCapacity, ALIGN_NUM);
    if (ubCapacity < ALIGN_NUM) {
        ubCapacity = ALIGN_NUM;
    }
    // inner > 1 时按 softmax 轴之后的连续列方向切块，否则按 softmax 轴切块
    const int64_t tileAxis = (inner > 1) ? inner : axisLen;
    int64_t ubFactor = CeilAlign(tileAxis, ALIGN_NUM);
    if (ubFactor < ALIGN_NUM) {
        ubFactor = ALIGN_NUM;
    }
    if (ubFactor > ubCapacity) {
        ubFactor = ubCapacity;
    }

    // 按行切分到各核
    int64_t blockDim = (rowNum > 0) ? rowNum : 1;
    if (blockDim > coreNum) {
        blockDim = coreNum;
    }
    int64_t blockFactor = CeilDiv(rowNum, blockDim);
    if (blockFactor < 1) {
        blockFactor = 1;
    }

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->rowNum = rowNum;
    tiling->axisLen = axisLen;
    tiling->inner = inner;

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
