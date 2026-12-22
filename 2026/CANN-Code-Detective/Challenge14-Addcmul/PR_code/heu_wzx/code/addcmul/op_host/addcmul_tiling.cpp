#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"
namespace optiling {
static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* ctx)
{
    const auto* shape = ctx->GetInputShape(0);
    const auto* desc = ctx->GetInputDesc(0);
    const auto* attrs = ctx->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(ctx, shape);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, desc);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, attrs);
    const float* scale = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, scale);
    const int64_t elements = shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(elements <= 0 || elements % 16 != 0, OP_LOGE(ctx, "unsupported element count"), return ge::GRAPH_FAILED);
    auto* data = ctx->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx, data);
    data->totalNum = elements;
    const uint32_t blocks = (elements >= 2048 && elements % 2048 == 0) ? 4 : 1;
    data->blockFactor = elements / blocks;
    data->ubFactor = 512;
    data->value = *scale;
    auto* workspace = ctx->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, workspace);
    workspace[0] = 0;
    ctx->SetBlockDim(blocks);
    const auto key = desc->GetDataType() == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    ctx->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}
struct AddcmulCompileInfo {};
static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* ctx)
{
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);
}
