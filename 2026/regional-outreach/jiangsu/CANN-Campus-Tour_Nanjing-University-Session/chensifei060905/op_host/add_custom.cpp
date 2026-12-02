// add_custom 算子 Host 侧实现：算子原型注册、Shape 推导、Tiling 实现
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8;  // 使用的 AI Core 数量
const uint32_t TILE_NUM = 8;   // 每个 Core 上的数据分块数
// Tiling 函数：获取输入 shape，设置 TilingData、BlockDim，并序列化为内核可读取的 tiling 参数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    // 取输入 x 的总元素数（2D shape [N2, N1] 时即为 N2 * N1）
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();
    // 设置参与计算的 AI Core 数量
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    // 序列化 TilingData 并写回 Tiling 上下文
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    // add_custom 不需要额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// Shape 推导：输出 z 的 shape 与输入 x 一致
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *z_shape = context->GetOutputShape(0);
    *z_shape = *x_shape;
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 算子原型注册：输入 x、y，输出 z，均为 float16 / ND
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 第一个输入 x
        this->Input("x")
            .ParamType(REQUIRED)    // 输入必选
            .DataType({ge::DT_FLOAT16})    // 支持的数据类型：float16
            .Format({ge::FORMAT_ND})       // 支持的数据格式：ND
            .UnknownShapeFormat({ge::FORMAT_ND});  // 未知 Shape 情况下的默认 Format
        // 第二个输入 y
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 输出 z
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 关联 Shape 推导函数
        this->SetInferShape(ge::InferShape);
        // 关联 Tiling 函数，并注册算子支持的 AI 处理器型号
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910");
        this->AICore().AddConfig("ascend310p");
        this->AICore().AddConfig("ascend310b");
        this->AICore().AddConfig("ascend910b");
    }
};

// 结束算子注册
OP_ADD(AddCustom);
}  // namespace ops
