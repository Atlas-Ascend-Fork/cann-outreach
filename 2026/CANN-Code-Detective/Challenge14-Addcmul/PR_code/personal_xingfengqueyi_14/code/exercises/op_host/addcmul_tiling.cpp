/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

const uint32_t TILE_NUM = 16;

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    auto inputShape = context->GetInputShape(0);
    auto attrs = context->GetAttrs();
    auto tiling = context->GetTilingData<AddcmulTilingData>();
    auto currentWorkspace = context->GetWorkspaceSizes(1);
    if (!inputDesc || !inputShape || !attrs || !tiling || !currentWorkspace) {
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
    if (totalLength > 0xFFFFFFFFLL) {
        // uint32 字段无法表示的超大张量，提前返回失败
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->tileNum = TILE_NUM;

    // 3. 读取属性 value（float，必选），经 tilingData 下发到 kernel 侧使用
    const float* value = attrs->GetAttrPointer<float>(0);
    tiling->value = (value != nullptr) ? *value : 1.0f;

    // 4. 配置启动核数
    context->SetBlockDim(8);

    // 5. 配置 workspace 大小
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
