#include <vector>
#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

using namespace ge;

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({DT_FLOAT16})
            .Format({FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({DT_FLOAT16})
            .Format({FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({DT_FLOAT16})
            .Format({FORMAT_ND});
        this->Attr("coreNum")
            .Int();

        this->AICore()
            .SetTiling(optiling::AddCustomTilingData);
    }
};

REGISTER_OP(AddCustom, AddCustom);

} // namespace ops
