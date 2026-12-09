/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧 Tiling 实现
 *
 * 使用说明：msopgen 生成的 op_host/add_custom.cpp 中已包含算子原型注册代码
 *（namespace ops）与 shape/数据类型推导（namespace ge；Add 算子输出 = 输入，无需修改）。
 * 只需将该文件中的 TilingFunc 函数替换为下面的实现，保留其余自动生成代码不变。
 */
#include <cstddef>
#include <cstdint>
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_NUM = 8;  // 参与计算的 AI Core（向量 block）数
const uint32_t TILE_NUM = 8;   // 每个核上的数据分块数

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 2 维 ND [N2, N1] 格式下数据连续存放，总元素数 = N2 * N1
    uint32_t totalLength = static_cast<uint32_t>(
        context->GetInputShape(0)->GetOriginShape().GetShapeSize());

    context->SetSimdNumBlocks(BLOCK_NUM);
    // 注意：旧版 CANN 中该 API 可能为 context->SetBlockDim(BLOCK_NUM)，以本地版本文档为准

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;  // 本算子不使用 workspace

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling
