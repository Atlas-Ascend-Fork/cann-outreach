#include "atanh_custom_tiling.h"
#include "register/op_registry.h"
#include "tiling/platform/platform.h"

// host 侧算子注册与 Tiling 实现
// 输入: x, shape [N4, N3, N2, N1], dtype float16, format ND
// 输出: y, 同 x
static ge::graphStatus AtanhCustomTilingFunc(gert::TilingContext *context)
{
    // 获取输入 shape，计算总元素数
    auto xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xShape->GetStorageShape().GetDim(i));
    }

    AtanhCustomTilingData tilingData;
    tilingData.totalLength = totalLength;
    tilingData.tileNum = 1;

    // 多核切分：按 AI Core 数平分
    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    context->SetBlockDim(coreNum);

    tilingData.SetDataPtr(context->GetRawTilingData()->GetData());
    *context->GetRawTilingData() = tilingData;
    context->GetRawTilingData()->SetDataSize(sizeof(AtanhCustomTilingData));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AtanhCustomInferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    *yShape = *xShape;  // 输出 shape 与输入相同
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AtanhCustomInferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);  // 输出 dtype 与输入一致: float16
    return ge::GRAPH_SUCCESS;
}

// 注册算子：名称 atanh，1 输入 1 输出
namespace ops {
REG_OP(AtanhCustom)
    .INPUT(x, TensorType({DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT16}))
    .ATTR(active_type, Int(0))
    .OP_END();
}  // namespace ops

namespace optiling {
REGISTER_OP_TILING(AtanhCustom, AtanhCustomTilingFunc, AtanhCustomInferShapeFunc, AtanhCustomInferDataTypeFunc);
}  // namespace optiling
