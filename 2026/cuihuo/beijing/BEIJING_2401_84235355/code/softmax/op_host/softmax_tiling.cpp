#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t TILE_LENGTH = 2048;

int64_t CeilDivide(int64_t count, int64_t width)
{
    return count / width + (count % width != 0);
}
} // namespace

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<SoftmaxTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (input == nullptr || desc == nullptr || platformInfo == nullptr ||
        tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const int64_t numCores = platform.GetCoreNumAiv();
    if (numCores <= 0) {
        return ge::GRAPH_FAILED;
    }

    const auto& shape = input->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    const auto* axisAttr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    int64_t axis = axisAttr == nullptr ? -1 : *axisAttr;
    if (axis < 0) {
        axis += rank;
    }
    if (axis < 0 || axis >= rank) {
        return ge::GRAPH_FAILED;
    }

    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t i = 0; i < axis; ++i) {
        outer *= shape.GetDim(i);
    }
    for (int64_t i = axis + 1; i < rank; ++i) {
        inner *= shape.GetDim(i);
    }
    const int64_t axisSize = shape.GetDim(axis);
    if (outer < 0 || inner < 0 || axisSize < 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t workItems = inner == 0 ? 0 : outer * CeilDivide(inner, TILE_LENGTH);
    const int64_t perCore = std::max<int64_t>(1, CeilDivide(workItems, numCores));
    tiling->totalNum = outer * axisSize * inner;
    tiling->blockFactor = perCore;
    tiling->ubFactor = TILE_LENGTH;
    tiling->axisSize = axisSize;
    tiling->innerSize = inner;
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, CeilDivide(workItems, perCore))));

    switch (desc->GetDataType()) {
        case ge::DT_FLOAT16:
            context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_FP16));
            break;
        case ge::DT_FLOAT:
            context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_FP32));
            break;
        case ge::DT_BF16:
            context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_BF16));
            break;
        default:
            return ge::GRAPH_FAILED;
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
