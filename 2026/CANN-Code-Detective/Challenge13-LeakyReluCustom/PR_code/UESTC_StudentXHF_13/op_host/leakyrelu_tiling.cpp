#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"

namespace optiling {
static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    auto* platform = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    OP_CHECK_NULL_WITH_CONTEXT(context, platform);
    const float* slope = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, slope);
    const auto dtype = desc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "unsupported dtype"), return ge::GRAPH_FAILED);
    const int64_t count = shape->GetStorageShape().GetShapeSize();
    constexpr uint32_t TILE = 256;
    OP_CHECK_IF(count <= 0 || count % TILE != 0,
        OP_LOGE(context, "input must contain aligned tiles"), return ge::GRAPH_FAILED);
    auto ascendc = platform_ascendc::PlatformAscendC(platform);
    uint32_t cores = ascendc.GetCoreNumAiv();
    OP_CHECK_IF(cores == 0, OP_LOGE(context, "no vector cores"), return ge::GRAPH_FAILED);
    uint32_t blockDim = cores >= 8 ? 8 : cores;
    while (blockDim > 1 && (count / blockDim) % TILE != 0) --blockDim;
    OP_CHECK_IF(count % blockDim != 0 || (count / blockDim) % TILE != 0,
        OP_LOGE(context, "cannot split input evenly"), return ge::GRAPH_FAILED);
    auto* data = context->GetTilingData<LeakyreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    data->totalLength = static_cast<uint32_t>(count);
    data->tileNum = static_cast<uint32_t>(count / blockDim / TILE);
    data->negativeSlope = *slope;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{ return ge::GRAPH_SUCCESS; }
struct LeakyreluCompileInfo {};
IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);
} // namespace optiling
