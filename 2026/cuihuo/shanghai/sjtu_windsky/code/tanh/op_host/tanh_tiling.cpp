#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/tanh_tiling_data.h"
#include "../op_kernel/tanh_tiling_key.h"

namespace optiling {
static ge::graphStatus TanhTilingFunc(gert::TilingContext* context)
{
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    auto* info = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<TanhTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!shape || !desc || !info || !tiling || !workspace) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(info);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const int64_t n = shape->GetStorageShape().GetShapeSize();
    const int64_t elemBytes = dtype == ge::DT_FLOAT ? 4 : 2;
    const int64_t alignment = 32 / elemBytes;
    const int64_t bytesPerElem = 2 * TANH_QUEUE_DEPTH * elemBytes + TANH_FLOAT_BUFFERS * sizeof(float);
    const int64_t capacity = (ubBytes / bytesPerElem / alignment) * alignment;
    if (n < 0 || cores < 1 || capacity < alignment) {
        return ge::GRAPH_FAILED;
    }
    // Distribute aligned chunks, retaining a partial DMA block on the last core.
    constexpr int64_t chunk = 1024;
    const int64_t chunks = n > 0 ? 1 + (n - 1) / chunk : 1;
    const int64_t chunksPerCore = 1 + (chunks - 1) / cores;
    const int64_t block = chunksPerCore * chunk;
    tiling->totalNum = n;
    tiling->blockFactor = block;
    tiling->ubFactor = std::min({block, capacity, TANH_MAX_TILE});
    context->SetBlockDim(1 + (chunks - 1) / chunksPerCore);
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(TANH_TPL_SCH_MODE_0)
                                                  : GET_TPL_TILING_KEY(TANH_TPL_SCH_MODE_1));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForTanh([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct TanhCompileInfo {};
IMPL_OP_OPTILING(Tanh).Tiling(TanhTilingFunc).TilingParse<TanhCompileInfo>(TilingParseForTanh);
} // namespace optiling
