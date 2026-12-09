/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Host 侧实现：算子原型注册、Shape/数据类型推导、Tiling 实现
 *
 * 算子定义: z = x + y（逐元素加法）
 *   - 输入: x, y —— 2 维张量 [N2, N1], dtype=float16, format=ND
 *   - 输出: z    —— 2 维张量 [N2, N1], dtype=float16, format=ND
 */

#include "register/op_def_registry.h"

#include "../op_kernel/add_custom_tiling.h"

namespace optiling {

// 参与计算的 AI Core 数（ascend910b 为 24；310 系列为 8，其他卡型请按对应 AI Core 数调整）
constexpr uint32_t BLOCK_DIM = 24;

/**
 * @brief add_custom 算子 Tiling 函数
 *
 * 逐元素加法无元素间依赖，仅需将总元素数写入 TilingData，
 * 多核均分调度由 Kernel 侧（GetBlockIdx/GetBlockNum）完成。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // x、y 形状一致（2 维 [N2, N1]），取输入 0 的总元素数作为总计算量
    const auto &xOriginShape = context->GetInputShape(0)->GetOriginShape();
    const uint32_t totalLength = static_cast<uint32_t>(xOriginShape.GetShapeSize());

    context->SetSimdNumBlocks(BLOCK_DIM);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;

    // 本算子无需额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * @brief Shape 推导: 输出 z 与输入 x 形状相同（逐元素运算）
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    gert::Shape *outputShape = context->GetOutputShape(0);
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导: 输出 z 与输入 x 数据类型相同
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * @brief add_custom 算子原型定义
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

        this->SetInferShape(ge::InferShape)
             .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
