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

constexpr uint32_t WS_SYS_SIZE = 0;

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

    const auto* input = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    if (!input || !context->GetInputDesc(0)) return ge::GRAPH_FAILED;
    const auto& shape = input->GetStorageShape();
    const int64_t rank = shape.GetDimNum();
    const auto* dim = attrs ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    int64_t axis = dim ? *dim : -1;
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) return ge::GRAPH_FAILED;
    tiling->outer = 1;
    tiling->inner = 1;
    tiling->axis = shape.GetDim(axis);
    for (int64_t i = 0; i < axis; ++i) tiling->outer *= shape.GetDim(i);
    for (int64_t i = axis + 1; i < rank; ++i) tiling->inner *= shape.GetDim(i);
    tiling->isBfloat = context->GetInputDesc(0)->GetDataType() == ge::DT_BF16;
    const int storageBytes = context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT ? 4 : 2;
    const int alignElems = 32 / storageBytes;
    tiling->columnTile = 0;
    int64_t width = SOFTMAX_COLUMN_TILE;
    if (tiling->inner > 1 && tiling->axis > 0 &&
        tiling->inner <= UINT32_MAX / storageBytes && ubSize >= 176 * 1024) {
        const int64_t capacity = tiling->axis <= 1024 ? SOFTMAX_UB_ELEMENTS / tiling->axis : 128;
        width = capacity < SOFTMAX_COLUMN_TILE ? capacity : SOFTMAX_COLUMN_TILE;
        tiling->columnTile = width / alignElems * alignElems;
        width = tiling->columnTile;
    }
    int64_t tasks = tiling->outer * ((tiling->inner + width - 1) / width);
    if (tiling->inner == 1 && tiling->axis == 2) tasks = (tiling->outer + 1023) / 1024;
    else if (tiling->inner == 1 && tiling->axis > 0 && tiling->axis <= 128 && tiling->outer >= 32)
        tasks = (tiling->outer + 31) / 32;
    context->SetBlockDim(tasks == 0 ? 1 : (tasks < coreNum ? tasks : coreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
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
