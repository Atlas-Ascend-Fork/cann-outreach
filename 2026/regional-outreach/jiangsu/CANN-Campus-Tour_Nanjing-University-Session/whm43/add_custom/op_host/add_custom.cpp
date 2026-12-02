/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现：
 *        算子原型注册、Shape 推导、数据类型推导与 Tiling 实现。
 *        算子功能：z = x + y（逐元素加法）
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

const uint32_t NUM_BLOCKS = 8;  // 使用的 AI Core 数量（BlockDim）

/**
 * Tiling 函数：根据输入张量 shape 计算 Tiling 参数
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 获取输入 x 的总元素个数（2D [N2, N1] 张量为 N2 * N1）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // 设置使用的 AI Core 数量
    context->SetBlockDim(NUM_BLOCKS);

    // 填充 TilingData 结构体，传递给 Kernel 侧
    AddCustomTiling *tiling = context->GetTilingData<AddCustomTiling>();
    tiling->totalLength = totalLength;

    // 本算子无需额外 workspace
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * Shape 推导：输出 z 与输入 x 形状相同
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * 数据类型推导：输出 z 与输入 x 数据类型相同
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * AddCustom 算子原型定义
 */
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

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 目标 AI 处理器系列，需与 CMakeLists.txt 中 ASCEND_SOC_SERIES 保持一致
    }
};

OP_ADD(AddCustom);

}  // namespace ops
