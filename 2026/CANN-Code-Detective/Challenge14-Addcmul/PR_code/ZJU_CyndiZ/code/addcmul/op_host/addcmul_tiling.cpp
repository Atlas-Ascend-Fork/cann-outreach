#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"
namespace optiling {
static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context) {
    const auto* shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(total <= 0 || total % 16 != 0, OP_LOGE(context, "unaligned input"), return ge::GRAPH_FAILED);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* value = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, value);
    auto* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = total; tiling->blockFactor = total; tiling->ubFactor = 1024; tiling->value = *value;
    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0;
    context->SetBlockDim(1);
    const auto* desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const uint64_t key = desc->GetDataType() == ge::DT_FLOAT16 ?
        GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context) { return ge::GRAPH_SUCCESS; }
struct AddcmulCompileInfo {};
IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);
}
