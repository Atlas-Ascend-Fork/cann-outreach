/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 *
 * 将输入视为 [outer, reduceLen, inner] 三维视图，沿中间轴做 softmax。
 *   - inner == 1: 每个 (outer) 行在 GM 中连续，走行 softmax；
 *   - inner >  1: 每个 64 列分块是一列组，走列分块路径。
 * 工作项数（inner==1 为 outer；inner>1 为 outer*ceilDiv(inner,64)）按 blockDim 均分，kernel 侧复算。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t INNER_TILE = 64;        // 列分块路径每块列数
constexpr int64_t L_TILE_HALF = 128;      // half/bfloat16 每块行数
constexpr int64_t L_TILE_FLOAT = 128;     // float 每块行数（<=255，kernel 用 uint8 repeat）

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is %ld", coreNum), return ge::GRAPH_FAILED);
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

    const gert::StorageShape* inShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShapePtr);
    const gert::Shape& shape = inShapePtr->GetStorageShape();

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);

    int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    int64_t dim = *dimPtr;
    if (rank == 0) {
        dim = 0;
    } else if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(
        dim < 0 || (rank > 0 && dim >= rank),
        OP_LOGE(context, "dim %ld out of range for rank %ld", dim, rank),
        return ge::GRAPH_FAILED);

    int64_t outer = 1;
    int64_t reduceLen = 1;
    int64_t inner = 1;
    if (rank > 0) {
        for (int64_t i = 0; i < dim; ++i) {
            outer *= shape.GetDim(i);
        }
        reduceLen = shape.GetDim(dim);
        for (int64_t i = dim + 1; i < rank; ++i) {
            inner *= shape.GetDim(i);
        }
    }
    OP_CHECK_IF(
        reduceLen <= 0 || outer <= 0 || inner <= 0,
        OP_LOGE(context, "invalid reduce shape outer=%ld reduceLen=%ld inner=%ld", outer, reduceLen, inner),
        return ge::GRAPH_FAILED);

    // 工作项：inner==1 时每行一个；inner>1 时每 64 列一块，共 outer*numChunks 个
    int64_t numChunks = (inner == 1) ? 1 : CeilDiv(inner, INNER_TILE);
    int64_t workItems = outer * numChunks;
    int64_t blockDim = coreNum < workItems ? coreNum : workItems;
    if (blockDim < 1) {
        blockDim = 1;
    }
    int64_t perCore = CeilDiv(workItems, blockDim);
    blockDim = CeilDiv(workItems, perCore);

    ge::DataType dtype = context->GetInputDesc(0)->GetDataType();
    uint64_t tilingKey = 0;
    int64_t lTile = L_TILE_HALF;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
        lTile = L_TILE_HALF;
    } else if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
        lTile = L_TILE_FLOAT;
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
        lTile = L_TILE_HALF;
    } else {
        OP_LOGE(context, "unsupported input dtype %d", static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }
    if (lTile > 255) {
        lTile = 255;
    }
    if (lTile > reduceLen) {
        lTile = reduceLen;
    }
    if (lTile < 1) {
        lTile = 1;
    }

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->outer = outer;
    tiling->inner = inner;
    tiling->reduceLen = reduceLen;
    tiling->innerTile = INNER_TILE;
    tiling->lTile = lTile;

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
