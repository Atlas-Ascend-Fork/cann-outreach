#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"
namespace optiling {
static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    auto* platform = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platform);
    auto p = platform_ascendc::PlatformAscendC(platform);
    const auto cores = p.GetCoreNumAiv();
    OP_CHECK_IF(cores == 0, OP_LOGE(context, "no cores"), return ge::GRAPH_FAILED);
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const int64_t count = shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(count <= 0 || count % 16 != 0, OP_LOGE(context, "unsupported count"), return ge::GRAPH_FAILED);
    const uint32_t blocks = cores >= 8 && count >= 8192 && count % 8192 == 0 ? 8 : 1;
    auto* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = count;
    tiling->blockFactor = count / blocks;
    tiling->ubFactor = 256;
    auto* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0;
    context->SetBlockDim(blocks);
    context->SetTilingKey(desc->GetDataType() == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
struct GeluCompileInfo {};
static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);
}
