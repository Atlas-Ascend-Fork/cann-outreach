#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

constexpr uint32_t MINIMAL_WORKSPACE = 16 * 1024 * 1024;

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name) {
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
        this->SetWorkspaceSize(MINIMAL_WORKSPACE);

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.SetCoreType("AIV");
        std::initializer_list<const char *> socVersionList = {
            "Ascend310P1",
            "Ascend310P3",
            "Ascend610",
            "Ascend615",
            "Ascend190P3",
            "Ascend910",
            "Ascend910b",
        };
        aiCoreConfig.SetSocVersion(socVersionList);
        this->AICore().SetConfig(aiCoreConfig);
        this->AICore().SetTileShape(
            "AddCustom",
            {
                {"format", {{"ND"}}},
                {"dtype", {{"float16"}}},
            });
    }
};

REGISTER_OP(AddCustom);
