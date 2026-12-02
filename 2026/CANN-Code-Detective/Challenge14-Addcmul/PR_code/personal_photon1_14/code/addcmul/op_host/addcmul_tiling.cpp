#include "register/op_def_registry.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {
static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetInputDesc(0) == nullptr ||
        context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = context->GetInputDesc(0)->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = context->GetInputShape(0)->GetStorageShape();
    for (size_t index = 1; index < 3; ++index) {
        const auto* otherShape = context->GetInputShape(index);
        const auto* otherDesc = context->GetInputDesc(index);
        if (otherShape == nullptr || otherDesc == nullptr || otherDesc->GetDataType() != dtype ||
            otherShape->GetStorageShape() != shape) {
            return ge::GRAPH_FAILED;
        }
    }
    const float* value = context->GetAttrs()->GetAttrPointer<float>(0);
    auto* tiling = context->GetTilingData<AddcmulTilingData>();
    if (value == nullptr || tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t DT_X = static_cast<uint32_t>(dtype);
    ASCENDC_TPL_SEL_PARAM(context, DT_X);
    uint64_t totalLength = 1;
    for (size_t index = 0; index < shape.GetDimNum(); ++index) {
        const int64_t dim = shape.GetDim(index);
        if (dim < 0 || (dim != 0 && totalLength > UINT32_MAX / static_cast<uint64_t>(dim))) {
            return ge::GRAPH_FAILED;
        }
        totalLength *= static_cast<uint64_t>(dim);
    }
    tiling->totalLength = totalLength;
    tiling->tileNum = 8;
    tiling->value = *value;
    context->SetBlockDim(totalLength == 0 ? 1 : 8);
    context->GetRawTilingData()->SetDataSize(sizeof(AddcmulTilingData));
    auto* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForAddcmul(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
struct AddcmulCompileInfo {};
IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);
}
