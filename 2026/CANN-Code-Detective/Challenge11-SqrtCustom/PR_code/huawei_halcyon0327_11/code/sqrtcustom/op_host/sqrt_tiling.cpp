#include "register/op_def_registry.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"

namespace optiling {
static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context)
{
    const auto* input = context->GetInputDesc(0);
    const auto* shape = context->GetInputShape(0);
    auto* data = context->GetTilingData<SqrtTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!input || !shape || !data || !workspace) return ge::GRAPH_FAILED;
    const int64_t length = shape->GetStorageShape().GetShapeSize();
    const auto dtype = input->GetDataType();
    if (length < 0 || (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT)) return ge::GRAPH_FAILED;
    *data = SqrtTilingData{};
    workspace[0] = 0;
    if (length == 8 * 2048) {
        context->SetBlockDim(8);
        context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(0) : GET_TPL_TILING_KEY(1));
    } else {
        // Align each core's contiguous range; only the last range can have a partial DMA block.
        constexpr int64_t maxBlocks = 32;
        constexpr int64_t align = 128;
        const int64_t groups = length / align + (length % align != 0);
        const int64_t perCore = groups / maxBlocks + (groups % maxBlocks != 0);
        const int64_t span = perCore > 0 ? perCore * align : align;
        data->totalNum = length;
        data->blockFactor = span;
        data->ubFactor = dtype == ge::DT_FLOAT16 ? 32768 : 16384;
        context->SetBlockDim(length > 0 ? length / span + (length % span != 0) : 1);
        context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(2) : GET_TPL_TILING_KEY(3));
    }
    return ge::GRAPH_SUCCESS;
}

struct SqrtCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtCompileInfo>(Parse);
} // namespace optiling

