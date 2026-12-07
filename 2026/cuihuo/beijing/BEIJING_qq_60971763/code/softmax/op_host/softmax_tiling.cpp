#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {
static int64_t DivUp(int64_t n, int64_t d)
{
    return n / d + (n % d != 0);
}

static ge::graphStatus MakeLayout(const gert::Shape& shape, int64_t dim, SoftmaxTilingData& layout)
{
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    const int64_t effectiveRank = std::max<int64_t>(rank, 1);
    if (dim < -effectiveRank || dim >= effectiveRank) {
        return ge::GRAPH_FAILED;
    }
    if (dim < 0) {
        dim += effectiveRank;
    }
    layout = {1, 1, 1};
    bool empty = false;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t size = shape.GetDim(i);
        if (size < 0) {
            return ge::GRAPH_FAILED;
        }
        empty |= size == 0;
    }
    if (empty) {
        layout.outer = 0;
        return ge::GRAPH_SUCCESS;
    }
    int64_t total = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t size = shape.GetDim(i);
        if (total > std::numeric_limits<int64_t>::max() / size) {
            return ge::GRAPH_FAILED;
        }
        total *= size;
        if (i < dim) {
            layout.outer *= size;
        } else if (i == dim) {
            layout.axis = size;
        } else {
            layout.inner *= size;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    auto* layout = context->GetTilingData<SoftmaxTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* info = context->GetPlatformInfo();
    if (!x || !desc || !layout || !workspace || !info) {
        return ge::GRAPH_FAILED;
    }
    const auto* dim = attrs ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    if (MakeLayout(x->GetStorageShape(), dim ? *dim : -1, *layout) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    switch (desc->GetDataType()) {
        case ge::DT_FLOAT16: context->SetTilingKey(GET_TPL_TILING_KEY(0)); break;
        case ge::DT_FLOAT:   context->SetTilingKey(GET_TPL_TILING_KEY(1)); break;
        case ge::DT_BF16:    context->SetTilingKey(GET_TPL_TILING_KEY(2)); break;
        default: return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(info);
    const int64_t cores = platform.GetCoreNumAiv();
    if (cores <= 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t tasks = layout->outer * DivUp(layout->inner, SoftmaxLayout::COLUMNS);
    if (layout->inner == 1 && layout->axis <= SoftmaxLayout::SHORT_AXIS) {
        tasks = DivUp(layout->outer, SoftmaxLayout::ROW_BATCH);
    }
    context->SetBlockDim(std::max<int64_t>(1, std::min(tasks, cores)));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(Parse);
} // namespace optiling
