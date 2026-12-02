/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：算子原型注册、Shape/DataType 推导、Tiling 计算。
 *
 * 算子定义：z = x + y（逐元素加法）
 *   - 输入：x, y   float16 / ND / 2 维 [N2, N1]
 *   - 输出：z       float16 / ND / 2 维 [N2, N1]
 */

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

// 使用的 AICore 核数（Atlas A2 系列常用 8 核配置）
constexpr uint32_t NUM_BLOCKS = 8;

/**
 * Tiling 函数：根据输入 Shape 计算 Tiling 参数并下发到核函数（Kernel）侧。
 *
 * 多核切分策略：总数据量 N 平均分给 NUM_BLOCKS 个核，
 * 前 (N % NUM_BLOCKS) 个核各多取 1 个元素，保证数据不丢、不重，
 * 且对任意数据量（含小于核数的极小数据）均成立。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->baseLength = totalLength / NUM_BLOCKS;
    tiling->remainder = totalLength % NUM_BLOCKS;

    // 本算子不需要 GM workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
/**
 * Shape 推导：逐元素运算，输出 Shape 与输入 x 一致（x、y 需同 Shape）。
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * DataType 推导：输出数据类型与输入一致（原型仅注册 float16）。
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x、y 与输出 z：float16 + ND
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 关联 Shape / DataType 推导函数（算子入图场景使用）
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数，并注册算子支持的 AI 处理器型号
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b"); // 需与顶层 CMakeLists.txt 的 ASCEND_SOC_SERIES 保持一致；
                                      // 其他芯片请同步修改（ascend910c / ascend950 / ascend310p3 等）
    }
};
// 结束算子注册
OP_ADD(AddCustom);
} // namespace ops
