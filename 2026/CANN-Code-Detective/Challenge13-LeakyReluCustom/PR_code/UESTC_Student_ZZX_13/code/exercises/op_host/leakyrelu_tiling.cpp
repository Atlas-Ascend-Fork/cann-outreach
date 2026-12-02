#include "register/op_def_registry.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"
namespace optiling {
static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    const auto* desc = context->GetInputDesc(0);
    const auto* shape = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    if (desc == nullptr || shape == nullptr || attrs == nullptr) return ge::GRAPH_FAILED;
    const float* slope = attrs->GetAttrPointer<float>(0);
    if (slope == nullptr) return ge::GRAPH_FAILED;
    if (desc->GetDataType() != ge::DT_FLOAT && desc->GetDataType() != ge::DT_FLOAT16)
        return ge::GRAPH_FAILED;
    uint32_t DT_X = static_cast<uint32_t>(desc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);
    const uint64_t total = shape->GetStorageShape().GetShapeSize();
    if (total == 0 || total > UINT32_MAX) return ge::GRAPH_FAILED;
    const uint32_t alignment = desc->GetDataType() == ge::DT_FLOAT16 ? 16U : 8U;
    const uint32_t cores = total >= 8192 && total % (8U * alignment) == 0 ? 8U : 1U;
    const uint32_t blockLength = static_cast<uint32_t>((total + cores - 1) / cores);
    const uint32_t tileNum = (blockLength + 1023U) / 1024U;
    auto* tiling = context->GetTilingData<LeakyreluTilingData>();
    if (tiling == nullptr) return ge::GRAPH_FAILED;
    tiling->totalLength = static_cast<uint32_t>(total);
    tiling->tileNum = tileNum;
    tiling->negativeSlope = *slope;
    context->SetBlockDim(cores);
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
struct LeakyreluCompileInfo {};
IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);
}
