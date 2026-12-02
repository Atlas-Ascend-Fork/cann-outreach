/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含三部分内容：
 * 1. optiling::TilingFunc —— Tiling 计算函数；
 * 2. ge::InferShape / ge::InferDataType —— 形状与数据类型推导；
 * 3. ops::AddCustom —— 算子原型注册（OpDef）。
 *
 * 算子定义：
 *   - 输入 x、y：float16，ND，2 维 [N2, N1]
 *   - 输出 z  ：float16，ND，2 维 [N2, N1]
 *   - 数学公式：z = x + y（逐元素相加）
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 参与计算的 Core 数量
const uint32_t NUM_BLOCKS = 8;
// 每个 Core 上的数据分块个数
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入为 2 维张量 [N2, N1]，总数据量 = N2 * N1
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不需要 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
/**
 * @brief 形状推导：输出 shape 等于输入 x 的 shape（逐元素运算，形状不变）
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：输出 dtype 等于输入 dtype（float16）
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：float16，ND 格式
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y：float16，ND 格式
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z：float16，ND 格式
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 关联形状/类型推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数，并注册算子支持的 AI 处理器型号
        // 注意：ascendxxx 为占位符，请替换为实际的 AI 处理器系列
        //（如 Ascend910B），并与 CMake 的 ASCEND_SOC_SERIES 保持一致
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascendxxx");
    }
};
// 结束算子注册
OP_ADD(AddCustom);
}  // namespace ops
