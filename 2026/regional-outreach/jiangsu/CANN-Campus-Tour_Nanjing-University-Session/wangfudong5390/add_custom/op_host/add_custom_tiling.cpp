/**
 * @file add_custom_tiling.cpp
 * @brief AddCustom 算子 Host 侧 Tiling 实现。
 *
 * 负责计算每个 AIV Block 的数据切分参数，并通过 TilingData 传递给 Kernel。
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

const uint32_t NUM_BLOCKS = 8;   // AIV Block 数量（参与切分的 Block 数）
const uint32_t TILE_NUM = 8;     // 每个 Block 内部分块数量

ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 总数据量 = 输入张量 x 的元素总数
    // 本算子 Shape 为 2 维 [N2, N1]，因此元素数 = N2 * N1
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不使用额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling
