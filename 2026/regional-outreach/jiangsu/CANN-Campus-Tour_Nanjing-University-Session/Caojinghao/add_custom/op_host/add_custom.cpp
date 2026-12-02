#include "add_custom_tiling.h"

#include "register/op_def_registry.h"
#include "register/op_tiling_registry.h"

using namespace ge;

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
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

        this->AICore().SetTilingDataType(OpDef::TilingDataType::TPL_TILING_DATA_STRUCT_DEF);

        OpAICoreConfiguration config;
        config.SetDynamicCompileStaticFilePath(__FILE__);
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend310p", config);
        this->AICore().AddConfig("ascend310b", config);
    }
};

OP_ADD(AddCustom);
}

namespace optiling {
constexpr uint32_t BLOCK_DIM = 2;
constexpr uint32_t TILE_NUM = 8;
constexpr uint32_t HALF_NUM_PER_COPY_ALIGN = 16;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (auto dim : xShape->GetStorageShape()) {
        totalLength *= dim;
    }

    const uint32_t alignFactor = BLOCK_DIM * TILE_NUM * HALF_NUM_PER_COPY_ALIGN;
    if (totalLength == 0 || totalLength % alignFactor != 0) {
        return ge::GRAPH_FAILED;
    }

    AddCustomTilingData tiling;
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(totalLength / alignFactor * HALF_NUM_PER_COPY_ALIGN);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetWorkspaceSize(0);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OP_TILING(AddCustom, TilingFunc);
}
