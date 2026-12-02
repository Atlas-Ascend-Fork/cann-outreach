/*!
 * \file    relu_def.cpp
 * \brief   Relu 算子定义（原型注册）
 *
 * 算子规格：
 *   - 输入：x，float16，ND 格式，4D shape [N4, N3, N2, N1]
 *   - 输出：y，float16，ND 格式，与输入同 shape
 */
#include "register/op_def_registry.h"

namespace ops {

class Relu : public OpDef {
public:
    explicit Relu(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->AICore()
            .AddConfig("ascend910")
            .AddConfig("ascend910b")
            .AddConfig("ascend310p");
    }
};

OP_ADD(Relu);

} // namespace ops
