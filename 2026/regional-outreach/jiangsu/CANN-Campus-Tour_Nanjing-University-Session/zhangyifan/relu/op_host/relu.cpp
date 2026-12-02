/**
 * Relu 算子原型注册
 * 输入：x —— float16，4 维 [N4, N3, N2, N1]，ND 格式
 * 输出：y —— float16，shape 与 x 相同
 */
#include "register/op_def_registry.h"

namespace ops {

class ReluOp : public OpDef {
public:
    explicit ReluOp(const std::string &name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
    }
};

REGISTER_OP(Relu);
} // namespace ops
