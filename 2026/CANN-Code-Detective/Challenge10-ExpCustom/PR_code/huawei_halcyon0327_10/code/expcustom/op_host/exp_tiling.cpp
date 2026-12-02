#include "register/op_def_registry.h"
#include "../op_kernel/exp_tiling_data.h"
#include "../op_kernel/exp_tiling_key.h"

namespace optiling {
static ge::graphStatus ExpTilingFunc(gert::TilingContext* context)
{
    const auto* descriptor = context->GetInputDesc(0);
    const auto* input = context->GetInputShape(0);
    if (descriptor == nullptr || input == nullptr) return ge::GRAPH_FAILED;
    const auto& shape = input->GetStorageShape();
    if (shape.GetDimNum() != 2 || shape.GetDim(0) != 8 || shape.GetDim(1) != 2048)
        return ge::GRAPH_FAILED;
    const auto dtype = descriptor->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) return ge::GRAPH_FAILED;

    auto* data = context->GetTilingData<ExpTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (data == nullptr || workspace == nullptr) return ge::GRAPH_FAILED;
    // The fixed-shape profile uses the public template's default tiling record.
    data->totalNum = 0;
    data->blockFactor = 1;
    data->ubFactor = 0;
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(EXP_TPL_SCH_MODE_0)
                                                   : GET_TPL_TILING_KEY(EXP_TPL_SCH_MODE_1));
    context->SetBlockDim(8);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

struct ExpCompileInfo {};
static ge::graphStatus TilingParseForExp(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(Exp).Tiling(ExpTilingFunc).TilingParse<ExpCompileInfo>(TilingParseForExp);
} // namespace optiling