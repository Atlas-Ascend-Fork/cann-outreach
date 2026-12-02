#include "register/op_def_registry.h"

namespace ops {

class Atanh : public OpDef {
public:
    Atanh()
    {
        this->Input("x")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 4 维 shape [N4, N3, N2, N1] 由输入动态给定，不在此约束
        this->AICore().SetTiling("Atanh");
    }
};

REGISTER_OP(Atanh);
} // namespace ops
