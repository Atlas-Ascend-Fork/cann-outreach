#include "atanh_tiling.h"

#include "graph/operator_reg.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace optiling {

// Host 侧 tiling 函数：计算输入元素总数并切分
static ge::graphStatus AtanhTilingFunc(gert::TilingContext* context)
{
    // 输入为 4 维 [N4, N3, N2, N1]，ND 格式
    const gert::Shape* inputShape = context->GetInputShape(0);
    GE_CHECK_NOTNULL(inputShape);

    uint32_t totalLength = 1;
    for (size_t i = 0; i < inputShape->GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(inputShape->GetDim(i));
    }

    uint32_t blockDim = 1;
    context->SetBlockDim(blockDim);

    // 每个 tile 最大处理 32K 个元素，按 8 元素对齐
    uint32_t maxTileLength = 32768;
    uint32_t tileNum = (totalLength + maxTileLength - 1) / maxTileLength;
    if (tileNum == 0) {
        tileNum = 1;
    }

    AtanhTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static graphStatus InferShapeFunc(gert::InferShapeContext* context)
{
    // 输出 shape 与输入 shape 完全一致
    context->SetOutputShape(0, context->GetInputShape(0));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataTypeFunc(gert::InferDataTypeContext* context)
{
    // 输入输出均为 float16
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

IMPL_OP(Atanh)
    .InferShape(InferShapeFunc)
    .InferDataType(InferDataTypeFunc);

} // namespace ge

// 注册 tiling 函数
namespace optiling {
static ge::graphStatus RegisterAtanhTiling(gert::TilingContext* context)
{
    return AtanhTilingFunc(context);
}
ge::REGISTER_OPS_TILINGFUNC(Atanh, RegisterAtanhTiling);
} // namespace optiling
