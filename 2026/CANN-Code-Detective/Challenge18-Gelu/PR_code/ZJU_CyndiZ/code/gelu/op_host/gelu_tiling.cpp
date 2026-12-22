#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"
namespace optiling {
static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    auto shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    auto desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    auto data = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    auto workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(total <= 0 || total % 16 != 0, OP_LOGE(context, "unsupported shape"), return ge::GRAPH_FAILED);
    workspace[0] = 0;
    data->totalNum = total;
    data->blockFactor = total;
    data->ubFactor = 1024;
    context->SetBlockDim(1);
    uint64_t key = desc->GetDataType() == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}
struct GeluCompileInfo {};
static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);
}
