#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    const gert::StorageShape *xShape = context->GetInputShape(0);
    int64_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }
    tiling.totalLength = static_cast<uint32_t>(totalLength);
    tiling.tileNum = 8; // 核内循环分片次数

    context->SetTilingKey(1);
    context->SetBlockDim(8); // 使用的AI Core核数
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
class AddCustomOp : public OpDef {
public:
    explicit AddCustomOp(const char *name) : OpDef(name)
    {
        this->Input("x")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingFunc);
    }
};

REGISTER_OP(AddCustomOp);
} // namespace ops
