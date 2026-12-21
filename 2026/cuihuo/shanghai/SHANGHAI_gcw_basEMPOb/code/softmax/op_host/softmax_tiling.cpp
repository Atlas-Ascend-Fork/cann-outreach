/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 *
 * 把输入视为 [outer, reduce, inner] 三块，其中 reduce 为 dim 轴长度。
 *   - inner == 1（dim 为末轴）：每个任务单元是一行连续的 reduce 个元素；
 *   - inner > 1（dim 为非末轴）：任务单元为 (outer, inner 分块)。
 * 计算统一使用 float32，UB 空间按 float 临时缓冲 + 输入输出队列估算。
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
constexpr int64_t UB_ALIGN_BYTES = 32;
// 只使用 UB 的 3/4，给队列管理 / 对齐 / Reduce 临时空间留余量
constexpr int64_t UB_USE_NUM = 3;
constexpr int64_t UB_USE_DEN = 4;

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

static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context, int64_t& outer, int64_t& reduce, int64_t& inner, ge::DataType& dataType)
{
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    gert::Shape shape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    int64_t dim = -1;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(
        dim < 0 || dim >= rank, OP_LOGE(context, "Softmax: dim %ld out of range for rank %ld", dim, rank),
        return ge::GRAPH_FAILED);

    outer = 1;
    reduce = 1;
    inner = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outer *= shape.GetDim(i);
    }
    reduce = shape.GetDim(dim);
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= shape.GetDim(i);
    }

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT && dataType != ge::DT_BF16,
        OP_LOGE(context, "Softmax: unsupported dtype %d", static_cast<int>(dataType)), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static void FillCommonTiling(
    gert::TilingContext* context, SoftmaxTilingData* tiling, int64_t outer, int64_t reduce, int64_t inner,
    int64_t numUnits, int64_t unitsPerCore, int64_t reduceTile, int64_t innerTile, int64_t numInnerTiles,
    int64_t lastDim)
{
    tiling->totalNum = outer * reduce * inner;
    tiling->outer = outer;
    tiling->reduce = reduce;
    tiling->inner = inner;
    tiling->numUnits = numUnits;
    tiling->unitsPerCore = unitsPerCore;
    tiling->blockFactor = unitsPerCore;
    tiling->reduceTile = reduceTile;
    tiling->innerTile = innerTile;
    tiling->ubFactor = lastDim != 0 ? reduceTile : innerTile;
    tiling->numInnerTiles = numInnerTiles;
    tiling->lastDim = lastDim;
}

// 非 static：由 softmax_def.cpp 中的 AICore().SetTiling 引用绑定。
ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    int64_t outer;
    int64_t reduce;
    int64_t inner;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, outer, reduce, inner, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const int64_t elemBytes = (dataType == ge::DT_FLOAT) ? 4 : 2;
    const int64_t usableUb = static_cast<int64_t>(ubSize) * UB_USE_NUM / UB_USE_DEN;
    const bool empty = (outer == 0) || (reduce == 0) || (inner == 0);
    const int64_t lastDim = (inner == 1) ? 1 : 0;

    int64_t numUnits = 0;
    int64_t unitsPerCore = 1;
    int64_t reduceTile = reduce > 0 ? reduce : 1;
    int64_t innerTile = inner > 0 ? inner : 1;
    int64_t numInnerTiles = 1;

    if (!empty) {
        if (lastDim != 0) {
            // 末轴：每行需要 float 工作行 + float 归约临时 + 输入输出队列
            const int64_t bytesPerElem = elemBytes + 4 + 4;
            const int64_t alignElem = UB_ALIGN_BYTES / elemBytes;
            int64_t tile = FloorAlign(usableUb / bytesPerElem, alignElem);
            if (tile < alignElem) {
                tile = alignElem;
            }
            reduceTile = reduce < tile ? reduce : tile;
            numUnits = outer;
        } else {
            // 非末轴：需要 float 工作行 + max + sum 三个 float 缓冲，外加输入输出队列
            const int64_t bytesPerElem = elemBytes + 4 + 4 + 4;
            int64_t tile = FloorAlign(usableUb / bytesPerElem, UB_ALIGN_BYTES / 4);
            if (tile < UB_ALIGN_BYTES / 4) {
                tile = UB_ALIGN_BYTES / 4;
            }
            innerTile = inner < tile ? inner : tile;
            numInnerTiles = CeilDiv(inner, innerTile);
            numUnits = outer * numInnerTiles;
        }

        int64_t usedCoreNum = coreNum < numUnits ? coreNum : numUnits;
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }
        unitsPerCore = CeilDiv(numUnits, usedCoreNum);
        usedCoreNum = CeilDiv(numUnits, unitsPerCore);
        context->SetBlockDim(usedCoreNum);
    } else {
        context->SetBlockDim(1);
    }

    FillCommonTiling(
        context, tiling, outer, reduce, inner, numUnits, unitsPerCore, reduceTile, innerTile, numInnerTiles,
        lastDim);

    uint64_t tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling