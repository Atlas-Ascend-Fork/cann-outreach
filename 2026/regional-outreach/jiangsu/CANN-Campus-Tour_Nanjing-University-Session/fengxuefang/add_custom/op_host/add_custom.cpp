#include "register/register.h"
#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

using namespace ge;

namespace ops {

class AddCustom : public OpDef {
 public:
  explicit AddCustom(const char *name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("z")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("tileLength").AttrType(OPTIONAL).Int(2048);

    this->AICore()
        .SetTiling("AddCustom")
        .AddConfig("ascend910")
        .AddConfig("ascend310p")
        .AddConfig("ascend910b");
  }
};

OP_ADD(AddCustom);

}  // namespace ops
