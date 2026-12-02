#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

namespace ge {
// Shape推导：Add算子的输出shape等于输入x的shape
ge::graphStatus InferShape(const ge::OperatorDesc &op, ge::ShapeManager &shapeManager)
{
    const auto &xShape = op.InputDesc(0)->GetOriginShape();
    shapeManager.SetOutputShape(0, xShape);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace optiling {
const uint32_t BLOCK_DIM = 8; // 参与计算的AI Core核数（block维度）
const uint32_t TILE_NUM = 8;  // 每个核上总计算数据分块个数

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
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

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // AddCustom算子的第一个输入
        this->Input("x")
            .ParamType(REQUIRED)             // 代表输入必选
            .DataType({ge::DT_FLOAT16})      // 输入支持的数据类型：float16
            .Format({ge::FORMAT_ND})         // 输入支持的数据格式：ND
            .UnknownShapeFormat({ge::FORMAT_ND}); // 未知Shape情况下的Format的默认值
        // AddCustom算子的第二个输入
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // AddCustom算子的输出
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 关联InferShape函数
        this->SetInferShape(ge::InferShape);
        // 关联Tiling函数
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 注册算子支持的AI处理器型号，请替换为实际支持的AI处理器型号（如 ascend910b / ascend310p）
        this->AICore().AddConfig("ascend910b");
    }
};
// 结束算子注册
OP_ADD(AddCustom);
} // namespace ops
