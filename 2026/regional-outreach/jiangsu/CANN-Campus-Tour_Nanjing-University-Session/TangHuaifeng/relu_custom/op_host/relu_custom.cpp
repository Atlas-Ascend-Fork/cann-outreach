/*
 * @file relu_custom.cpp (op_host)
 * host侧: 算子原型注册 (shape/type推导) + tiling 策略
 * 算子: ReluCustom, 输入 x (float16, ND, 4维 [N4, N3, N2, N1]), 输出 y = max(x, 0)
 */
#include "relu_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8; // 使用的核数, 与 kernel 侧 USE_CORE_NUM 保持一致

// 取第 idx 维; 维度不足时按 1 处理, 使展平逻辑对任意维度都成立
static inline int64_t DimOrOne(const gert::Shape &shape, size_t idx)
{
    return idx < shape.GetDimNum() ? shape.GetDim(idx) : 1;
}

// tiling 策略: 展平总量传给 kernel, 8 核均分; 同时下发原始 4 维 shape 供参考
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    const gert::Shape &xShape = context->GetInputShape(0)->GetOriginShape();
    uint32_t totalLength = xShape.GetShapeSize();

    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_n4(static_cast<uint32_t>(DimOrOne(xShape, 0)));
    tiling.set_n3(static_cast<uint32_t>(DimOrOne(xShape, 1)));
    tiling.set_n2(static_cast<uint32_t>(DimOrOne(xShape, 2)));
    tiling.set_n1(static_cast<uint32_t>(DimOrOne(xShape, 3)));
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// shape推导: y 与 x 同形状 [N4, N3, N2, N1]
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}

// dtype推导: y 与 x 同类型 (DT_FLOAT16)
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class ReluCustom : public OpDef {
public:
    explicit ReluCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(ReluCustom);
} // namespace ops
