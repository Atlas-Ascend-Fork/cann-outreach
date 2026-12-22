#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"
namespace optiling {
static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const auto coreNum = platform.GetCoreNumAiv();
    const auto* shape = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    const auto* desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const float* scalar = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, scalar);
    const int64_t count = shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(count <= 0 || count % 16 != 0,
        OP_LOGE(context, "unsupported element count"), return ge::GRAPH_FAILED);
    const uint32_t blocks = (count >= 8192 && count % 8192 == 0 && coreNum >= 8) ? 8 : 1;
    auto* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = count;
    tiling->blockFactor = count / blocks;
    tiling->ubFactor = 256;
    tiling->value = *scalar;
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    context->SetBlockDim(blocks);
    const auto key = desc->GetDataType() == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
struct AddcmulCompileInfo {};
IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);
}
