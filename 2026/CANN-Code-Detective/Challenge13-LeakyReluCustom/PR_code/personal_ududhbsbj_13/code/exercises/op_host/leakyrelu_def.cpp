/*!
 * \file leakyrelu_def.cpp
 * \brief LeakyReLU 算子定义：单输入 x + 标量属性 negative_slope -> 单输出 y
 */
#include "register/op_def_registry.h"

namespace ops {
class Leakyrelu : public OpDef {
public:
    explicit Leakyrelu(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // 必选属性：负半轴斜率 alpha（float）
        this->Attr("negative_slope").Float();
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Leakyrelu);
} // namespace ops
