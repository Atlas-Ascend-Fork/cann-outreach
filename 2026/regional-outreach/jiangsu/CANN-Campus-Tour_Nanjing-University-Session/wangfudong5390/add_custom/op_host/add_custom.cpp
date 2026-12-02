/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现：原型注册、Shape/DataType 推断、Tiling 绑定。
 *
 * 构建目标示例为 Atlas A2 系列（ascend910b），请按实际 AI 处理器型号替换。
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    // z 的 shape 与 x 相同（逐元素加法，保持 2 维 [N2, N1]）
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // z 的数据类型与 x 相同（float16）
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
        // 输入/输出均为 float16、ND、2 维 [N2, N1]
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
            .AddConfig("ascend910b");  // 请按实际 AI 处理器型号替换，与 CMake 的 SOC 保持一致
    }
};

OP_ADD(AddCustom);

}  // namespace ops
