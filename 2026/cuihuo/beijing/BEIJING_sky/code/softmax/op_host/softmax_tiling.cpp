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
constexpr int64_t UB_ALIGN_BYTES = 32;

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

static inline int64_t AlignUp32(int64_t bytes)
{
    return CeilAlign(bytes, UB_ALIGN_BYTES);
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

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = (dtype == ge::DT_FLOAT) ? 4 : 2;

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& inputShape = inputShapePtr->GetStorageShape();
    int64_t rank = static_cast<int64_t>(inputShape.GetDimNum());

    int64_t dim = -1;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    if (rank <= 0) {
        OP_LOGE(context, "Softmax does not support scalar input");
        return ge::GRAPH_FAILED;
    }
    if (dim < 0) {
        dim += rank;
    }
    if (dim < 0 || dim >= rank) {
        OP_LOGE(context, "Softmax dim is out of range");
        return ge::GRAPH_FAILED;
    }

    // 把输入视作 [outer, reduceLen, inner]，softmax 沿 reduceLen 进行
    int64_t outer = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outer *= inputShape.GetDim(i);
    }
    int64_t reduceLen = inputShape.GetDim(dim);
    int64_t inner = 1;
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= inputShape.GetDim(i);
    }
    int64_t totalNum = outer * reduceLen * inner;
    if (outer <= 0 || reduceLen <= 0 || inner <= 0) {
        OP_LOGE(context, "Softmax input contains zero dimension");
        return ge::GRAPH_FAILED;
    }

    int64_t tileLen = 0;
    int64_t numTiles = 0;
    int64_t blockDim = 1;

    if (inner == 1) {
        // 最后一维 softmax：整行放入 UB。
        // 需要输入/输出各一份、fp32 计算缓冲（fp32 输入时复用输入缓冲）、
        // Reduce 临时空间与标量结果缓冲。
        int64_t xyBytes = AlignUp32(reduceLen * typeSize);
        int64_t fp32Bytes = (dtype == ge::DT_FLOAT) ? 0 : AlignUp32(reduceLen * static_cast<int64_t>(sizeof(float)));
        int64_t workBytes = AlignUp32((reduceLen / 16 + 8) * static_cast<int64_t>(sizeof(float)));
        int64_t needBytes = xyBytes * 2 + fp32Bytes + workBytes + 256;
        if (needBytes > static_cast<int64_t>(ubSize)) {
            OP_LOGE(context, "reduceLen is too large for UB in Softmax");
            return ge::GRAPH_FAILED;
        }
        blockDim = outer;
    } else {
        // 非最后一维 softmax：沿 inner 方向分块，每块需要
        // 输入/输出各一份、fp32 计算缓冲（fp32 输入时复用输入缓冲）、
        // 最大值与和两个 fp32 累加缓冲。
        int64_t bytesPerElem = 2 * typeSize + 3 * static_cast<int64_t>(sizeof(float));
        int64_t capacity = (static_cast<int64_t>(ubSize) - 1024) / bytesPerElem;
        int64_t alignElems = static_cast<int64_t>(UB_ALIGN_BYTES) / typeSize;
        capacity = capacity / alignElems * alignElems;
        if (capacity < 1) {
            OP_LOGE(context, "UB size is too small for Softmax");
            return ge::GRAPH_FAILED;
        }
        tileLen = (inner < capacity) ? inner : capacity;
        numTiles = CeilDiv(inner, tileLen);
        blockDim = outer * numTiles;
    }

    if (blockDim > coreNum) {
        blockDim = coreNum;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }

    tiling->totalNum = totalNum;
    tiling->outer = outer;
    tiling->reduceLen = reduceLen;
    tiling->inner = inner;
    tiling->tileLen = tileLen;
    tiling->numTiles = numTiles;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
    } else if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "Softmax unsupported input dtype");
        return ge::GRAPH_FAILED;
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
