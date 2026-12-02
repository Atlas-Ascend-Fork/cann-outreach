/*
 * @file relu.cpp (op_host)
 * host 侧: 算子原型注册 (shape/type 推导) + tiling 策略
 * 算子: Relu, 输入 x (float16, ND, [N4, N3, N2, N1]), 输出 y = max(x, 0)
 */
#include "relu_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8; // 使用的核数, 与 kernel 侧 USE_CORE_NUM 保持一致

// tiling 策略: 展平总量 (N4*N3*N2*N1) 传给 kernel, 8 核均分
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// shape 推导: y 与 x 同形状 [N4, N3, N2, N1], 且要求输入为 4 维
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    if (x_shape->GetDim() != 4) {
        return ge::GRAPH_FAILED;
    }
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}

// dtype 推导: y 与 x 同类型 (DT_FLOAT16)
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Relu : public OpDef {
public:
    explicit Relu(const char *name) : OpDef(name)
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
OP_ADD(Relu);
} // namespace ops
