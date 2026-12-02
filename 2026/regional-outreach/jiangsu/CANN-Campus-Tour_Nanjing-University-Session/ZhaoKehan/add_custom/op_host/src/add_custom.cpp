/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Host 侧实现：形状推断、数据类型推断与算子原型注册
 *
 * 算子功能：z = x + y（逐元素加法）
 *   输入：x —— 2D ND FP16 张量，shape 为 [N2, N1]
 *   输入：y —— 2D ND FP16 张量，shape 为 [N2, N1]
 *   输出：z —— 2D ND FP16 张量，shape 为 [N2, N1]
 */
#include <cstdint>

#include "add_custom.h"

namespace ge {

/**
 * @brief 形状推断：仅支持 2D 张量，不支持广播，输出 shape 与 x 相同
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }

    // 仅支持 2D 张量 [N2, N1]
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    // 不支持广播：x、y 各维大小必须一致，且不能为 0
    for (uint32_t i = 0; i < 2; ++i) {
        if (xShape->GetDim(i) == 0 || xShape->GetDim(i) != yShape->GetDim(i)) {
            return GRAPH_FAILED;
        }
    }

    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推断：输出数据类型与输入 x 相同（FP16）
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * @brief add_custom 算子原型定义
 *
 * 在构造函数中声明输入/输出及类型格式约束、形状推断函数、
 * 数据类型推断函数，以及 AI Core 的 Tiling 函数与目标处理器配置。
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::AddCustomTilingFunc)
            // 目标 AI 处理器系列，需与 CMake 中 ASCEND_SOC_SERIES 及实际硬件保持一致
            .AddConfig("ascend910b");
    }
};

// 注册 add_custom 算子原型
OP_ADD(AddCustom);

}  // namespace ops
