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
constexpr int64_t LAST_AXIS_TILE = 8192;
constexpr int64_t INNER_TILE = 256;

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
    const auto* input = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const auto& shape = input->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    const int64_t* attr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    int64_t dim = attr == nullptr ? -1 : *attr;
    if (dim < 0) {
        dim += rank;
    }
    if (dim < 0 || dim >= rank) {
        OP_LOGE(context, "softmax dim is out of range");
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize;
    int64_t coreNum;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS ||
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outer *= shape.GetDim(i);
    }
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= shape.GetDim(i);
    }
    const int64_t axis = shape.GetDim(dim);
    if (outer < 0 || inner < 0 || axis < 0) {
        return ge::GRAPH_FAILED;
    }
    uint64_t key;
    int64_t dataBytes;
    switch (desc->GetDataType()) {
        case ge::DT_FLOAT16:
            key = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
            dataBytes = 2;
            break;
        case ge::DT_FLOAT:
            key = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
            dataBytes = 4;
            break;
        case ge::DT_BF16:
            key = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
            dataBytes = 2;
            break;
        default:
            return ge::GRAPH_FAILED;
    }

    // Last-axis cores start on 32-byte boundaries even for unaligned rows.
    int64_t alignRows = 1;
    while (axis > 0 && axis * alignRows % (32 / dataBytes) != 0) {
        alignRows *= 2;
    }
    const int64_t maxTile = inner == 1 ? LAST_AXIS_TILE : INNER_TILE;
    const int64_t ubTile = static_cast<int64_t>(ubSize / 20) / 16 * 16;
    const int64_t tile = ubTile < maxTile ? ubTile : maxTile;
    if (tile <= 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t group = inner == 1 ? alignRows : 1;
    const int64_t tiles = inner == 1 ? 1 : (inner + tile - 1) / tile;
    const int64_t work = axis == 0 ? 0 : outer * tiles;
    const int64_t workGroups = (work + group - 1) / group;
    const int64_t blocks = workGroups <= 0 ? 1 : (coreNum < workGroups ? coreNum : workGroups);
    tiling->outer = outer;
    tiling->axis = axis;
    tiling->inner = inner;
    tiling->blockFactor = (workGroups + blocks - 1) / blocks * group;
    tiling->ubFactor = tile;

    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
