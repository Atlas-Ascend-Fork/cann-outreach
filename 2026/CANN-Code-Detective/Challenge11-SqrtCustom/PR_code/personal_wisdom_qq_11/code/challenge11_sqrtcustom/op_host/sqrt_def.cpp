/*!
 * \file sqrt_def.cpp
 * \brief Sqrt 算子注册（wisdom_qq 独立实现）
 */
#include "register/op_def_registry.h"

namespace ops {

class Sqrt : public OpDef {
public:
    explicit Sqrt(const char* name) : OpDef(name)
    {
        /* 逐元素入参 x：ND 布局，float / float16 双精度实例 */
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        /* 逐元素出参 y：与 x 同 dtype 同布局 */
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Sqrt);

}  // namespace ops
