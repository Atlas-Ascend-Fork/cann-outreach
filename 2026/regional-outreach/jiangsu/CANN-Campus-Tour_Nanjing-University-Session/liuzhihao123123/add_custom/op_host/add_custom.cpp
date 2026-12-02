/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现: TilingFunc + InferShape/InferDataType + 算子原型 (OpDef) 注册。
 *
 * 算子: add_custom, z = x + y (逐元素加法)
 * shape: 2 维 [N2, N1]   dtype: float16   format: ND
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8; // 使用的 AI Core (Block) 数量
const uint32_t TILE_NUM = 8;  // 单核内切分的 tile 数量

// TilingFunc: 框架在算子执行前调用, 完成 Block 划分与 tiling 参数填充
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    // 输入为 2 维 [N2, N1], 总元素数 = N2 * N1
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0; // 本算子不使用 workspace
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// 逐元素运算: 校验输入为 2 维且形状一致, 输出 shape 与输入 x 相同
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);

    // 本算子限定输入为 2 维张量
    if (xShape->GetRank() != 2 || yShape->GetRank() != 2) {
        return GRAPH_FAILED;
    }
    // 逐元素加法要求 x、y 形状一致
    if (xShape->GetDim(0) != yShape->GetDim(0) || xShape->GetDim(1) != yShape->GetDim(1)) {
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 逐元素运算: 输出 dtype 与输入 x 相同 (float16)
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
// 算子原型注册: 名称 add_custom, 输入 x、y, 输出 z, 均为 float16 / ND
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

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b")
            .AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
} // namespace ops
