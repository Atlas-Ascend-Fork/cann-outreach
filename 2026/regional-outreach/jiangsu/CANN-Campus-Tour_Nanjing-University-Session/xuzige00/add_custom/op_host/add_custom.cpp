#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ops {

class AddCustomOp : public OpDef {
public:
    explicit AddCustomOp(const char *name) : OpDef(name)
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
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Attr("totalLength")
            .Int()
            .Value(0);

        this->AICore()
            .SetTiling("AddCustomTiling")
            .SetFlag("kernel", "add_custom");
    }
};

REGISTER_OP(AddCustom, AddCustomOp);

} // namespace ops
