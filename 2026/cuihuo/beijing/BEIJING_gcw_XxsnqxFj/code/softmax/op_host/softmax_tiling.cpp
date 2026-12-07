/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MAX_ROW_CHUNK = 16384;
constexpr int64_t MAX_INNER_TILE = 8192;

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

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& shape = inputShape->GetStorageShape();
    int64_t totalNum = shape.GetShapeSize();
    int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    ge::DataType dataType = ge::DT_FLOAT;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr) {
        dataType = inputDesc->GetDataType();
    }
    int64_t typeSize = (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) ? 2 : 4;

    // 解析 dim，支持负向索引，缺省按最后一维
    int64_t dim = -1;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    int64_t outer = 1;
    int64_t axis = 1;
    int64_t inner = 1;
    if (rank > 0) {
        if (dim < 0) {
            dim += rank;
        }
        if (dim < 0) {
            dim = 0;
        }
        if (dim >= rank) {
            dim = rank - 1;
        }
        for (int64_t i = 0; i < dim; ++i) {
            outer *= shape.GetDim(i);
        }
        axis = shape.GetDim(dim);
        for (int64_t i = dim + 1; i < rank; ++i) {
            inner *= shape.GetDim(i);
        }
    }
    if (outer <= 0) {
        outer = 1;
    }
    if (axis <= 0) {
        axis = 1;
    }
    if (inner <= 0) {
        inner = 1;
    }

    // 依据 UB 容量选择分块大小：inner==1 时按行分块，否则按列块宽度
    int64_t budget = static_cast<int64_t>(ubSize) * 3 / 4;
    if (budget < 4096) {
        budget = 4096;
    }
    int64_t ubFactor = 1;
    int64_t blockFactor = 0;
    if (inner == 1) {
        int64_t perElem = 2 * typeSize + ((typeSize == 4) ? 0 : 4);
        int64_t cap = budget / perElem;
        if (cap > MAX_ROW_CHUNK) {
            cap = MAX_ROW_CHUNK;
        }
        if (cap < 1) {
            cap = 1;
        }
        ubFactor = (axis < cap) ? axis : cap;
    } else {
        int64_t perElem = 2 * typeSize + 12;
        int64_t cap = budget / perElem;
        if (cap > MAX_INNER_TILE) {
            cap = MAX_INNER_TILE;
        }
        if (cap < 1) {
            cap = 1;
        }
        // outer 较少时细分列块，保证多核负载均衡
        int64_t tilesPerOuter = 1;
        if (outer < coreNum) {
            tilesPerOuter = (coreNum + outer - 1) / outer;
        }
        if (tilesPerOuter < 1) {
            tilesPerOuter = 1;
        }
        int64_t innerTile = (inner + tilesPerOuter - 1) / tilesPerOuter;
        if (innerTile < 1) {
            innerTile = 1;
        }
        if (innerTile > cap) {
            innerTile = cap;
        }
        ubFactor = innerTile;
        blockFactor = (inner + ubFactor - 1) / ubFactor;
    }
    if (ubFactor < 1) {
        ubFactor = 1;
    }

    int64_t totalTasks = (inner == 1) ? outer : outer * ((inner + ubFactor - 1) / ubFactor);
    if (totalTasks < 1) {
        totalTasks = 1;
    }
    int64_t blockDim = (totalTasks < coreNum) ? totalTasks : coreNum;
    if (blockDim < 1) {
        blockDim = 1;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->outer = outer;
    tiling->axis = axis;
    tiling->inner = inner;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey：FP16 / BF16 / FP32
    uint64_t tilingKey;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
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
