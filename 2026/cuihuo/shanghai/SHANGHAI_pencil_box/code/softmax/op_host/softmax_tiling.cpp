/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 */

#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;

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

    auto input = context->GetInputShape(0);
    auto desc = context->GetInputDesc(0);
    if (!input || !desc) return ge::GRAPH_FAILED;
    const auto& shape = input->GetStorageShape();
    int64_t rank = shape.GetDimNum();
    auto attrs = context->GetAttrs();
    auto dim = attrs ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    int64_t axis = dim ? *dim : -1;
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank || rank > 5) return ge::GRAPH_FAILED;
    tiling->outer = 1;
    tiling->inner = 1;
    tiling->axis = shape.GetDim(axis);
    for (int64_t i = 0; i < rank; ++i) {
        int64_t n = shape.GetDim(i);
        if (n < 0) return ge::GRAPH_FAILED;
        if (i < axis) tiling->outer *= n;
        if (i > axis) tiling->inner *= n;
    }

    // Budget four element buffers at worst-case FP32 width, plus small reduction vectors.
    if (ubSize < 20 * 1024) return ge::GRAPH_FAILED;
    int64_t limit = static_cast<int64_t>((ubSize - 4096) / 16 / 16 * 16);
    int64_t units;
    if (tiling->inner == 1) {
        const bool pairs = tiling->axis == 2;
        int64_t requested = pairs ? 1024 : std::max<int64_t>(16, (tiling->axis + 15) / 16 * 16);
        tiling->capacity = std::min(requested, limit);
        units = pairs ? (tiling->outer + tiling->capacity / 2 - 1) / (tiling->capacity / 2) : tiling->outer;
    } else {
        // A strip of up to 128 columns and up to 16 adjacent reduction rows per DMA.
        int64_t width = std::min<int64_t>(128, std::max<int64_t>(16, (tiling->inner + 15) / 16 * 16));
        tiling->capacity = width * std::min<int64_t>(16, limit / width);
        units = tiling->outer * ((tiling->inner + width - 1) / width);
    }
    context->SetBlockDim(std::max<int64_t>(1, std::min(units, coreNum)));
    switch (desc->GetDataType()) {
        case ge::DT_FLOAT16: context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0)); break;
        case ge::DT_FLOAT: context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1)); break;
        case ge::DT_BF16: context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2)); break;
        default: return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
