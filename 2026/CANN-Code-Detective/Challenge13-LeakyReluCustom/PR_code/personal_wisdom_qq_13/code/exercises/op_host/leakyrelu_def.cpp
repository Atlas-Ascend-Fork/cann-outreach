/*!
 * \file leakyrelu_def.cpp
 * \brief LeakyReLU 算子注册（wisdom_qq 独立实现）
 */
#include "register/op_def_registry.h"

namespace ops {

class Leakyrelu : public OpDef {
public:
    explicit Leakyrelu(const char* name) : OpDef(name)
    {
        /* 输入 x：ND、float/float16、自动连续化 */
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        /* 输出 y：与 x 同规格 */
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        /* 属性 negative_slope（float，必选）：负半轴斜率，对齐
           torch.nn.functional.leaky_relu 的 negative_slope 语义 */
        this->Attr("negative_slope")
            .Float();

        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Leakyrelu);

}  // namespace ops
