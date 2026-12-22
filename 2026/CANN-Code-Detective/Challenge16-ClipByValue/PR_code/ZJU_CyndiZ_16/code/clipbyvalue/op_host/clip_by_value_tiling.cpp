#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"
namespace optiling {
static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context) {
    const auto* shape = context->GetInputShape(0); OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(total <= 0 || total % 16 != 0, OP_LOGE(context, "unaligned input"), return ge::GRAPH_FAILED);
    auto* td = context->GetTilingData<ClipByValueTilingData>(); OP_CHECK_NULL_WITH_CONTEXT(context, td);
    td->totalNum = total; td->blockFactor = total; td->ubFactor = 1024;
    size_t* ws = context->GetWorkspaceSizes(1); OP_CHECK_NULL_WITH_CONTEXT(context, ws); ws[0] = 0;
    context->SetBlockDim(1);
    const auto* desc = context->GetInputDesc(0); OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    context->SetTilingKey(desc->GetDataType() == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context) { return ge::GRAPH_SUCCESS; }
struct ClipByValueCompileInfo {};
IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);
}
