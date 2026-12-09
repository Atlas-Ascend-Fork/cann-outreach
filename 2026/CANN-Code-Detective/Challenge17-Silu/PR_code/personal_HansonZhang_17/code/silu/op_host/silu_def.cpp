/*!
 * \file silu_def.cpp
 * \brief Silu 算子定义（单输入、单输出、无属性）
 *
 * 与第 13 期 LeakyReLU 的差别：**没有 Attr**。
 * 第 17 期官方 desc 只规定了「输入 x / 输出 y，同 dtype 同形状」，没有属性。
 */
#include "register/op_def_registry.h"

namespace ops {
class Silu : public OpDef {
public:
    explicit Silu(const char* name) : OpDef(name)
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
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Silu);
} // namespace ops
