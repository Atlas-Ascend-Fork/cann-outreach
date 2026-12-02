// =============================================================================
// add_custom 算子 Host 侧实现
//
// 内容：
//   1. Tiling 实现（optiling::TilingFunc）：计算总数据量，设置 AI Core 数，
//      将切分调度信息写入 TilingData；
//   2. Shape 推导（ge::InferShape）：输出 z 的 shape 与输入 x 相同；
//   3. 数据类型推导（ge::InferDataType）：输出 z 的数据类型与输入 x 相同；
//   4. 算子原型注册（ops::AddCustom + OP_ADD）：声明输入 x/y、输出 z，
//      数据类型 float16（DT_FLOAT16）、数据格式 ND，并关联 Tiling 函数。
//
// 算子类型 AddCustom 按命名规则对应 Kernel 入口函数名 add_custom，
// 与 op_kernel/add_custom.cpp 中的实现一致。
// =============================================================================
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

// 参与计算的 AI Core 数量（可按硬件核数调整）
constexpr uint32_t NUM_BLOCKS = 8;

// Tiling 入口函数：由框架在算子调度时调用
ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入 x 的总元素个数（2D 形状 [N2, N1] 时为 N2 * N1）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 设置参与计算的 AI Core 数量
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 写入 Tiling 数据，供 Kernel 侧读取
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->blockNum = NUM_BLOCKS;

    // 本算子不需要外部 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

// Shape 推导：Add 算子的输出 shape 等于输入 shape
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导：输出数据类型与输入 x 一致
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

// 算子原型注册类
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：必选，float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：必选，float16，ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：必选，float16，ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 Shape 推导与数据类型推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数，并声明支持的 AI 处理器系列
        // （取值需与 CMake 中 ASCEND_SOC_SERIES 保持一致）
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("Ascend910B");
    }
};

// 注册算子
OP_ADD(AddCustom);

}  // namespace ops
