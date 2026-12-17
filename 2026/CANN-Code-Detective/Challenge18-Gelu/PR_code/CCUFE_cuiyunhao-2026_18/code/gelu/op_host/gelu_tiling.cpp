#include "register/op_def_registry.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    const auto* desc = context->GetInputDesc(0);
    const auto* input = context->GetInputShape(0);
    auto* tiling = context->GetTilingData<GeluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!desc || !input || !tiling || !workspace) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t key = dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0)
                                                 : GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
    context->SetTilingKey(key);

    const auto& shape = input->GetStorageShape();
    uint64_t total = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0 || (dim > 0 && total > UINT32_MAX / static_cast<uint64_t>(dim))) {
            return ge::GRAPH_FAILED;
        }
        total *= dim;
    }
    // 将连续区间按 64 个元素对齐，最后一核只写有效数据。
    constexpr uint32_t maxCores = 8;
    constexpr uint32_t tileSize = 512;
    const uint64_t groups = (total + 63) / 64;
    const uint32_t cores = groups >= maxCores ? maxCores : (groups == 0 ? 1 : groups);
    const uint64_t perCore = (groups + cores - 1) / cores * 64;
    tiling->totalNum = total;
    tiling->blockFactor = perCore;
    tiling->ubFactor = tileSize;
    context->SetBlockDim(total == 0 ? 1 : (total + perCore - 1) / perCore);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};
IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);
} // namespace optiling
