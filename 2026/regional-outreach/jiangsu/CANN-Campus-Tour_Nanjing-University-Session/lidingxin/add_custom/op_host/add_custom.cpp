// add_custom 算子 op_host 实现
// 职责: shape 推导、数据类型推导、Tiling 计算、算子原型注册(与框架对接)

#include "add_custom_tiling.h"

#include "register/op_def_registry.h"

using namespace ge;

namespace ge {

// shape 推导: z 与 x 同 shape ([N2, N1])
static graphStatus InferShapeFunc(g::InferenceContext *context)
{
    g::Shape shapeX = context->GetInputShape(0);
    g::Shape shapeY = context->GetInputShape(1);
    if (shapeX.GetShapeSize() != shapeY.GetShapeSize()) {
        return GRAPH_FAILED; // 逐元素加法要求 x/y 元素数一致
    }
    context->SetOutputShape(0, shapeX);
    return GRAPH_SUCCESS;
}

// dtype 推导: z 与 x 同类型 (float16)
static graphStatus InferDataTypeFunc(g::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace optiling {

static graphStatus TilingFunc(g::TilingContext *context)
{
    // 读取输入 shape, 计算总元素数
    g::Shape shapeX = context->GetInputShape(0);
    uint32_t totalLength = static_cast<uint32_t>(shapeX.GetShapeSize());

    // 单核执行, 每核分 2 片(与 kernel 侧双缓冲流水匹配)
    const uint32_t blockDim = 1;
    const uint32_t tileNum = 2;

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);

    // 填充 TilingData 并写入框架缓冲区
    TilingData tilingData;
    tilingData.set_totalLength(totalLength);
    tilingData.set_tileNum(tileNum);
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity());

    return GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {

// 算子原型: 输入 x, y (float16, ND), 输出 z (float16, ND)
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShapeFunc)
            .SetInferDataType(ge::InferDataTypeFunc)
            .SetTiling(optiling::TilingFunc);
    }
};

OP_ADD(AddCustom);
} // namespace ops
