/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：算子原型注册、Shape/DataType 推导、Tiling
 *
 * 算子数学：z = x + y（逐元素相加）
 *   - x、y、z 均为 float16，数据格式 ND，2 维同 shape（如 [N2, N1]）
 */
#include "register/op_def_registry.h"

#include "add_custom_tiling.h"

namespace optiling {
// 参与计算的 AI Core 数量（block 数）；Kernel 侧按该数量划分数据
const uint32_t NUM_BLOCKS = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入 x 展平后的元素总数
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // 设置参与计算的 AI Core 数量
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 填充 Tiling 数据
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;

    // 本算子不需要额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 输出 shape 与输入 x 的 shape 相同
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出数据类型与输入 x 的数据类型相同
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// add_custom 算子原型定义
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x、y 与输出 z：必选、float16、ND 格式
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 注册 Shape/DataType 推导
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // 注册 Tiling 函数与构建目标（需与 CMake 的 ASCEND_SOC_SERIES 保持一致）
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("Ascend910B3");
    }
};
OP_ADD(AddCustom);
}  // namespace ops
