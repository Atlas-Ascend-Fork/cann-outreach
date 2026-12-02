/*!
 * \file abs_def.cpp
 * \brief Abs 算子注册（wisdom_qq 独立实现）
 */
#include "register/op_def_registry.h"

namespace ops {

class Abs : public OpDef {
public:
    explicit Abs(const char* name) : OpDef(name)
    {
        /* 输入 x：ND、float/float16 双实例、自动连续化 */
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

        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Abs);

}  // namespace ops
