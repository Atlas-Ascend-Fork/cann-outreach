/**
 * host 侧算子注册：shape 推导、dtype 推导
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;
using namespace gert;

// shape 推导：z 的 shape 与输入 x 相同（x、y 需同 shape）
static graphStatus AddInferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return graphFailed;
    }
    *zShape = *xShape;
    return graphSuccess;
}

// dtype 推导：z 与输入 x 类型一致（float16）
static graphStatus AddInferDataType(gert::InferDataTypeContext *context)
{
    ge::DataType xDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, xDtype);
    return graphSuccess;
}

// 注册 shape 推导与 dtype 推导函数（算子名 add_custom，x/y 输入，z 输出）
IMPL_OP(add_custom)
    .InferShape(AddInferShape)
    .InferDataType(AddInferDataType);
