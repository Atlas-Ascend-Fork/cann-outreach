#include "register/op_def_registry.h"

namespace ops {

// 算子原型：AddCustom(x, y) -> z
// dtype: float16, format: ND, shape: 2 维 [N2, N1]
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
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

        this->AICore().SetTiling(optiling::TilingFunc);
        // 适配的 AI 处理器型号，按实际环境增删
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend310b");
    }
};

OP_ADD(AddCustom);

} // namespace ops
