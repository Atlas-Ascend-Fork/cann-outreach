#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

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
            .DataType({DT_FLOAT16})
            .Format({FORMAT_ND});
        // Ascend910B 系列默认；如需其他芯片请在此扩展
        this->Attr("coreType") = AttrValue::CreateFrom<std::string>("AiCore");

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true);
        this->SetAICoreSpecificConfig(aicoreConfig);
    }
};

OP_ADD(AddCustom);

} // namespace ops
