#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"
namespace optiling {
static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    auto* data = context->GetTilingData<SoftmaxTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!shape || !desc || !attrs || !platformInfo || !data || !workspace) return ge::GRAPH_FAILED;
    const auto& dims = shape->GetStorageShape();
    const int64_t rank = dims.GetDimNum();
    const int64_t* attr = attrs->GetInt(0);
    int64_t dim = attr ? *attr : -1;
    if (dim < 0) dim += rank;
    if (rank < 1 || rank > 5 || dim < 0 || dim >= rank) return ge::GRAPH_FAILED;
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t extent = dims.GetDim(i);
        if (extent <= 0) return ge::GRAPH_FAILED;
        int64_t* product = i < dim ? &outer : (i > dim ? &inner : nullptr);
        if (product) {
            if (*product > std::numeric_limits<int64_t>::max() / extent) return ge::GRAPH_FAILED;
            *product *= extent;
        }
    }
    const int64_t reduce = dims.GetDim(dim);
    if (outer > std::numeric_limits<int64_t>::max() / reduce ||
        outer * reduce > std::numeric_limits<int64_t>::max() / inner) return ge::GRAPH_FAILED;
    // Each non-last-axis task owns up to 256 independent columns.
    const int64_t tasks = inner == 1 ? outer : outer * ((inner + 255) / 256);
    data->outer = outer; data->reduce = reduce; data->inner = inner; data->tasks = tasks;
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t cores = platform.GetCoreNumAiv();
    if (cores <= 0) return ge::GRAPH_FAILED;
    context->SetBlockDim(static_cast<uint32_t>(std::min(tasks, cores)));
    workspace[0] = 0;
    switch (desc->GetDataType()) {
        case ge::DT_FLOAT16: context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_HALF)); break;
        case ge::DT_FLOAT: context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_FLOAT)); break;
        case ge::DT_BF16: context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_BFLOAT)); break;
        default: return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForSoftmax(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct SoftmaxCompileInfo {};
IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc)
    .TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);
}
