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
constexpr int64_t MIN_CHUNK = 256;
constexpr int64_t MAX_CHUNK = 16384;
constexpr int64_t MAX_INNER_TILE = 1024;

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

static ge::graphStatus GetDimAttr(gert::TilingContext* context, int64_t rank, int64_t& dim)
{
    int64_t dimValue = -1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dimValue = *dimPtr;
        }
    }
    OP_CHECK_IF(
        (dimValue < -rank) || (dimValue >= rank),
        OP_LOGE(context, "Softmax: dim %ld is out of range for rank %ld", dimValue, rank),
        return ge::GRAPH_FAILED);
    dim = dimValue < 0 ? dimValue + rank : dimValue;
    return ge::GRAPH_SUCCESS;
}

// 根据 dtype 选择 kernel 模板（schMode）：0=half, 1=float, 2=bfloat16
static ge::graphStatus GetTilingKey(gert::TilingContext* context, uint64_t& tilingKey, int64_t& typeSize)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
        typeSize = 2;
    } else if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
        typeSize = 4;
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
        typeSize = 2;
    } else {
        OP_LOGE(context, "Softmax: unsupported input dtype %d", static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }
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

    uint64_t tilingKey = 0;
    int64_t typeSize = 0;
    OP_CHECK_IF(
        GetTilingKey(context, tilingKey, typeSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetTilingKey error"),
        return ge::GRAPH_FAILED);

    // 形状分解：outer x dimSize x inner
    const gert::StorageShape* inShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShapePtr);
    gert::Shape inShape = EnsureNotScalar(inShapePtr->GetStorageShape());
    const int64_t rank = static_cast<int64_t>(inShape.GetDimNum());

    int64_t dim = 0;
    OP_CHECK_IF(
        GetDimAttr(context, rank, dim) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetDimAttr error"),
        return ge::GRAPH_FAILED);

    int64_t outer = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outer *= inShape.GetDim(i);
    }
    const int64_t dimSize = inShape.GetDim(dim);
    int64_t inner = 1;
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= inShape.GetDim(i);
    }
    const int64_t totalNum = outer * dimSize * inner;

    // UB 空间估算：入/出队列（各 1 份）+ 3 个 float 工作缓冲
    const int64_t perElemBytes = 2 * typeSize + 12;
    const int64_t availBytes = static_cast<int64_t>((ubSize * 3) / 4);
    int64_t chunk = (availBytes / perElemBytes) / 256 * 256;
    if (chunk < MIN_CHUNK) {
        chunk = MIN_CHUNK;
    }
    if (chunk > MAX_CHUNK) {
        chunk = MAX_CHUNK;
    }

    int64_t innerTile = inner > MAX_INNER_TILE ? MAX_INNER_TILE : inner;
    if (innerTile <= 0) {
        innerTile = 1;
    }

    // 任务划分：末轴按行切分，非末轴按 (outer, inner tile) 切分
    int64_t units = 0;
    if ((outer > 0) && (dimSize > 0) && (inner > 0)) {
        if (inner == 1) {
            units = outer;
        } else {
            const int64_t tiles = CeilDiv(inner, innerTile);
            units = outer * tiles;
        }
    }
    const int64_t usedBlocks = units > 0 ? (units < coreNum ? units : coreNum) : 1;

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = units > 0 ? CeilDiv(units, usedBlocks) : 0;
    tiling->ubFactor = chunk;
    tiling->outer = outer;
    tiling->dimSize = dimSize;
    tiling->inner = inner;
    tiling->innerTile = innerTile;
    tiling->lastDimChunk = chunk;
    tiling->usedBlocks = usedBlocks;

    context->SetBlockDim(static_cast<uint32_t>(usedBlocks));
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
