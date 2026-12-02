// Host 侧实现：Tiling 计算 + 算子原型注册
#include "register/op_def_registry.h"
#include "atanh_tiling.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8;   // 使用 8 个 AI Core 并行
const uint32_t TILE_NUM = 8;    // 每个核上数据分为 8 块

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    // 4维形状 [N4, N3, N2, N1] 展平后的元素总数
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    gert::Shape *outputShape = context->GetOutputShape(0);
    *outputShape = *inputShape;  // z 的 shape 与输入一致：[N4, N3, N2, N1]
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));  // float16
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 按实际芯片型号修改，如 ascend310b 等
    }
};
OP_ADD(Atanh);
} // namespace ops
