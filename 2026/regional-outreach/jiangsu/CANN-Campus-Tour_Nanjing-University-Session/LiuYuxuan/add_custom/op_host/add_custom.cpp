/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：shape 推导、tiling 计算与算子注册。
 */

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    TilingData tiling;
    // 2 维 ND 张量 [N2, N1]，元素总数 = N2 * N1
    uint32_t totalLength = 1;
    for (auto dim : *xShape) {
        totalLength *= static_cast<uint32_t>(dim);
    }
    tiling.set_totalLength(totalLength);

    context->SetBlockDim(8);
    context->SetTilingKey(1);

    const uint32_t tilingSize = context->GetRawTilingData()->GetCapacity();
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), tilingSize);
    context->GetRawTilingData()->SetDataSize(tilingSize);

    // 固定 16 字节对齐的工作空间大小，本算子无需额外工作空间
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 16;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // z = x + y，z 与 x、y 同形
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

static RegisterOpDef registerOp("AddCustom")
    .AICore()
    .SetTiling(optiling::TilingFunc)
    .SetInferShape(InferShapeFunc)
    .SetInferDataType(InferDataTypeFunc);

} // namespace ops
