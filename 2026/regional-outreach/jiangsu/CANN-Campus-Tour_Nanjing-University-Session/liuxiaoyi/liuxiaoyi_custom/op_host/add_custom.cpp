#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;
namespace AscendC {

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
        OpDefFactory::Instance().Register(this);
    }
};

OP_ADD(AddCustom);

static graphStatus InferShapeFunc(InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return graphStatus(ge::GRAPH_FAILED);
    }
    *zShape = *xShape;
    return graphStatus(ge::GRAPH_SUCCESS);
}

static graphStatus InferDataTypeFunc(InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return graphStatus(ge::GRAPH_SUCCESS);
}

IMPL_OP(AddCustom)
    .InferShape(InferShapeFunc)
    .InferDataType(InferDataTypeFunc);

} // namespace AscendC
