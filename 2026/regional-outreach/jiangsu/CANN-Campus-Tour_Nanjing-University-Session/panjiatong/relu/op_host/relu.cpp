/**
 * \file relu.cpp
 * \brief Relu 算子 Host 侧实现：算子原型注册、Shape/DataType 推导、Tiling 实现
 *
 * 算子属性：
 * - 输入 x：float16，ND 格式
 * - 输出 y：float16，ND 格式
 * - Shape：4 维 [N4, N3, N2, N1]（逐元素算子，其他维数同样适用）
 * - 计算：y = max(0, x)
 */

#include "../op_kernel/relu_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 启动的 AICore 数量。
// 请根据实际板卡调整：Atlas 300I Duo(310P) 为 8；910B 可配置为 20/24 等（不超过实际核数）
const uint32_t NUM_BLOCKS = 8;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 输入 shape 各维相乘得到总元素数（ND 格式下存储 shape 与逻辑 shape 一致）
    const gert::Shape* xShape = context->GetInputShape(0);
    const uint32_t totalLength = static_cast<uint32_t>(xShape->GetOriginShape().GetShapeSize());

    // 配置参与计算的 AICore 数（若当前 CANN 版本无 SetSimdNumBlocks，可改用 context->SetBlockDim(NUM_BLOCKS)）
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 填写 Tiling 数据结构，由框架传递给核函数
    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    tiling->totalLength = totalLength;

    // 本算子不需要额外 workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* context)
{
    // 逐元素算子：输出 shape 与输入完全一致
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    // 输出数据类型与输入一致
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Relu : public OpDef {
public:
    explicit Relu(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("Ascend910B"); // 构建目标，必须与顶层 CMakeLists.txt 的 ASCEND_SOC_SERIES 一致，按板卡型号修改
    }
};
OP_ADD(Relu);
} // namespace ops
