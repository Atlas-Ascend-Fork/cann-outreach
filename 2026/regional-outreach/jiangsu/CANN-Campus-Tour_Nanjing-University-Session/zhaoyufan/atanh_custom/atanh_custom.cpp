#include "atanh_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ops {

class AtanhCustom : public OpDef {
public:
    explicit AtanhCustom(const std::string &name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Attr("N4").Int();
        this->Attr("N3").Int();
        this->Attr("N2").Int();
        this->Attr("N1").Int();
        this->SetTselKey("atanh_custom");
    }
};

OP_ADD(AtanhCustom);

} // namespace ops
