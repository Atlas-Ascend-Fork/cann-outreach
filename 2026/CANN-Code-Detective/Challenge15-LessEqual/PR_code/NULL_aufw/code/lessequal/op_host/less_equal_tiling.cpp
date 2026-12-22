#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"
namespace optiling {
static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* ctx)
{
    const auto* shape = ctx->GetInputShape(0);
    const auto* desc = ctx->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, shape);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, desc);
    const int64_t count = shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(count <= 0 || count % 32 != 0,
        OP_LOGE(ctx, "unsupported element count"), return ge::GRAPH_FAILED);
    const uint32_t blocks = count >= 2048 && count % 2048 == 0 ? 4 : 1;
    auto* data = ctx->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx, data);
    data->totalNum = count;
    data->blockFactor = count / blocks;
    data->ubFactor = 512;
    auto* workspace = ctx->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, workspace);
    workspace[0] = 0;
    ctx->SetBlockDim(blocks);
    ctx->SetTilingKey(desc->GetDataType() == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
struct LessEqualCompileInfo {};
static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);
}
