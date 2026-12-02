/*
 * @file add_custom.cpp (op_host)
 * host侧: 算子原型注册 (shape/dtype推导) + tiling 策略
 * 算子: AddCustom, 输入 x/y (float16, ND, 2维 [N2, N1]), 输出 z = x + y
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8; // 启动核数, 与 kernel 侧 USE_CORE_NUM 保持一致

// tiling 策略: 校验形状约束, 将展平总量传给 kernel, kernel 按 8 核均分
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 形状约束: x/y 均为 2 维 [N2, N1] 且形状一致
    const gert::StorageShape &xShape = context->GetInputShape(0)->GetOriginShape();
    const gert::StorageShape &yShape = context->GetInputShape(1)->GetOriginShape();
    if (xShape.GetDimNum() != 2 || yShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 2; i++) {
        if (xShape.GetDim(i) != yShape.GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    TilingData tiling;
    uint32_t totalLength = xShape.GetShapeSize();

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
// shape推导: z 与 x 同形状 [N2, N1]
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *z_shape = context->GetOutputShape(0);
    if (x_shape == nullptr || z_shape == nullptr) {
        return GRAPH_FAILED;
    }
    *z_shape = *x_shape;
    return GRAPH_SUCCESS;
}

// dtype推导: z 与 x 同类型 (DT_FLOAT16)
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
} // namespace ops
