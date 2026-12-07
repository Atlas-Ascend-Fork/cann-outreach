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

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 根据输入 dtype 选择 tilingKey，并记录元素字节数
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    const bool isFp16Like = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    const bool isBf16 = (dtype == ge::DT_BF16);
    const int64_t typeSize = isFp16Like ? 2 : 4;

    // 解析输入 shape 与 dim 属性，把 softmax 归一化为 outer × axisLen × inner
    const gert::StorageShape* inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& shape = inputShapePtr->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    int64_t axis = -1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* dimPtr = (attrs != nullptr) ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    if (dimPtr != nullptr) {
        axis = *dimPtr;
    }
    if (rank == 0) {
        // 标量输入按单元素处理，输出恒为 1
        axis = 0;
    } else {
        if (axis < 0) {
            axis += rank;
        }
        OP_CHECK_IF(
            axis < 0 || axis >= rank,
            OP_LOGE(context, "dim %ld is out of range for rank %ld", axis, rank),
            return ge::GRAPH_FAILED);
    }

    int64_t outer = 1;
    int64_t axisLen = 1;
    int64_t inner = 1;
    if (rank > 0) {
        for (int64_t i = 0; i < axis; ++i) {
            outer *= shape.GetDim(static_cast<size_t>(i));
        }
        axisLen = shape.GetDim(static_cast<size_t>(axis));
        for (int64_t i = axis + 1; i < rank; ++i) {
            inner *= shape.GetDim(static_cast<size_t>(i));
        }
    }
    const int64_t vecNum = outer * inner;  // softmax 向量（行）个数
    const int64_t totalNum = vecNum * axisLen;

    // UB 切分：预留 32KB 系统空间，剩余按 sizeof(T) + float 缓存 + reduce 临时空间折算。
    // 每个 tile 需要 sizeof(T)+4 字节存放输入与中间结果，另按 1 字节/元素上界预留 reduce 临时空间。
    constexpr int64_t UB_RESERVED = 32 * 1024;
    constexpr int64_t MAX_TILE_ELEMS = 16384;
    int64_t available = static_cast<int64_t>(ubSize) - UB_RESERVED;
    if (available <= 0) {
        available = static_cast<int64_t>(ubSize) / 2;
    }
    int64_t ubFactor = available / (typeSize + 5);
    ubFactor = ubFactor / 32 * 32;
    if (ubFactor > MAX_TILE_ELEMS) {
        ubFactor = MAX_TILE_ELEMS;
    }
    if (ubFactor < 64) {
        ubFactor = 64;
    }

    // 按 softmax 向量个数切核，块间连续分配
    int64_t blockDim = 1;
    int64_t blockFactor = 0;
    if (vecNum > 0) {
        blockDim = (coreNum < vecNum) ? coreNum : vecNum;
        blockFactor = CeilDiv(vecNum, blockDim);
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->outer = outer;
    tiling->axisLen = axisLen;
    tiling->inner = inner;
    tiling->isBf16 = isBf16 ? 1 : 0;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    uint64_t tilingKey;
    if (isFp16Like) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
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
