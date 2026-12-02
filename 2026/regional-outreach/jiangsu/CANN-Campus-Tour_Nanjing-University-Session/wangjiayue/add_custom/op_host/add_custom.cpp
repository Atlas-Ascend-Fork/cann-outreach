// add_custom 算子 Host 侧实现：
// 1. 算子原型注册（输入 x、y，输出 z，均为 float16 / ND）
// 2. shape / dtype 推导
// 3. Tiling 计算（多核 + 内部循环次数）
#include "add_custom_tiling.h"
#include "register/op_registry.h"

using namespace ge;

namespace optiling {

// 切分参数：默认按 8 个 AI Core 并行，每核内部再分 8 段
constexpr uint32_t USE_CORE_NUM = 8;
constexpr uint32_t TILE_NUM = 8;

// Tiling 函数：计算核数与每核处理长度，写入 tiling data
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xShape->GetDim(i));
    }

    AddCustomTilingData tiling;
    context->SetBlockDim(USE_CORE_NUM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetSize());
    context->SetTilingKey(1);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

// 输出 z 与输入 x shape 一致（x、y 同 shape 逐元素相加）
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 输出 z 与输入 x dtype 一致（float16）
static ge::graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

// 注册算子原型：AddCustom，两个输入一个输出，均支持 float16 / ND
IMPL_OP(AddCustom)
    .InferShape(InferShapeFunc)
    .InferDataType(InferDataTypeFunc)
    .Tiling(optiling::TilingFunc);

} // namespace ops
