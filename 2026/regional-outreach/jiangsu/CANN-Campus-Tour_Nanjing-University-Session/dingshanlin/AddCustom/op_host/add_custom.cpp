#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t NUM_BLOCKS = 8;  // 多核并行：共启用 8 个 AI Core

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 获取输入 x 的元素总数（N2 * N1）作为总计算数据量
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;  // 本算子不需要额外 Workspace

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// Shape 推导：输出 z 与输入 x 同 shape（2 维 [N2, N1]）
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// DataType 推导：输出 z 与输入 x 同数据类型（float16）
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 算子原型注册：AddCustom(z = x + y)，x/y/z 均为 float16、ND 格式
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 第一个输入 x：必选，float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 第二个输入 y：必选，float16，ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：必选，float16，ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 Shape / DataType 推导函数
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        // 关联 Tiling 函数，并注册算子支持的 AI 处理器型号
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascendxxx");  // ascendxxx 请替换为实际 AI 处理器型号，与顶层 CMakeLists 的 ASCEND_SOC_SERIES 保持一致
    }
};

// 结束算子注册
OP_ADD(AddCustom);
}  // namespace ops
