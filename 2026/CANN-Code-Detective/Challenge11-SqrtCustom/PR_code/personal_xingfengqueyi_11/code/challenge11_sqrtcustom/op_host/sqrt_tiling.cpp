/*!
 * \file sqrt_tiling.cpp
 * \brief Sqrt 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"

namespace optiling {

const uint32_t TILE_NUM = 16;

static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    auto inputShape = context->GetInputShape(0);
    auto tiling = context->GetTilingData<SqrtTilingData>();
    auto currentWorkspace = context->GetWorkspaceSizes(1);
    if (!inputDesc || !inputShape || !tiling || !currentWorkspace) {
        return ge::GRAPH_FAILED;
    }

    // 1. 获取输入 dtype，按模板参数选择 tilingKey（float -> float 实例，float16 -> float16 实例）
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 2. 输入 shape 逐维相乘得到总元素数
    int64_t totalLength = 1;
    for (size_t i = 0; i < inputShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= inputShape->GetStorageShape().GetDim(i);
    }
    if (totalLength > 0xFFFFFFFFLL) {
        // uint32 字段无法表示的超大张量，提前返回失败
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->tileNum = TILE_NUM;

    // 3. 配置启动核数
    context->SetBlockDim(8);

    // 4. 配置 workspace 大小
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSqrt([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SqrtCompileInfo {};

IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtCompileInfo>(TilingParseForSqrt);

} // namespace optiling
