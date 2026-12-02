/*!
 * \file add_custom_tiling.cpp
 * \brief add_custom 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "../op_kernel/add_custom_tiling_data.h"
#include "../op_kernel/add_custom_tiling_key.h"

namespace optiling {

const uint32_t TILE_NUM = 16;

static ge::graphStatus AddCustomTilingFunc(gert::TilingContext* context)
{
    // 获取输入 dtype，按模板参数选择 tilingKey（float16 -> half 实例）
    auto inputDesc = context->GetInputDesc(0);
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 输入 shape 逐维相乘得到总元素数（本算子仅支持 2 维 [N2, N1]）
    AddCustomTilingData* tiling = context->GetTilingData<AddCustomTilingData>();
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    int32_t dataSz = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        dataSz *= xShape->GetStorageShape().GetDim(i);
    }
    tiling->totalLength = dataSz;
    tiling->tileNum = TILE_NUM;

    // 配置启动核数
    context->SetBlockDim(8);

    // 配置 workspace 大小
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddCustomCompileInfo {};

IMPL_OP_OPTILING(AddCustom).Tiling(AddCustomTilingFunc).TilingParse<AddCustomCompileInfo>(TilingParseForAddCustom);

} // namespace optiling
