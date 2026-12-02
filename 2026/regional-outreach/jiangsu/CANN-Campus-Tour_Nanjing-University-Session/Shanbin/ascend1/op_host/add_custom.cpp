#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t size = 1;
    for (auto dim : xShape->GetStorageShape()) {
        size *= static_cast<uint32_t>(dim);
    }
    context->SetBlockDim(1);
    tiling.set_size(size);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetSize());
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class AddCustom : public OpDef {
public:
    AddCustom()
    {
        this->SetOpType("add_custom");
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
    }
};
OP_ADD(AddCustom);

// shape 推导：z 的 shape 与 x 相同
IMPL_OP(AddCustom)
    .InferShape([](gert::InferShapeContext *context) -> ge::graphStatus {
        *context->MutableOutputShape(0) = *context->GetInputShape(0);
        return ge::GRAPH_SUCCESS;
    })
    .Tiling(optiling::TilingFunc);
}
