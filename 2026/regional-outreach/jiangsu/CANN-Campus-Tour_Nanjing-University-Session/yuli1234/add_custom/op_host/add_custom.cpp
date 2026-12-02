#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ops {

constexpr uint32_t TILE_NUM = 8;

// 形状推导：z 与 x 同形状 [N2, N1]
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导：z 为 float16
static ge::graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

// tiling 计算：按元素总数切分为 TILE_NUM 份
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (int64_t dim : xShape->GetDims()) {
        totalLength *= static_cast<uint32_t>(dim);
    }

    optiling::AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    context->SetBlockDim(1);
    return ge::GRAPH_SUCCESS;
}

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

        this->SetInferShape(InferShapeFunc)
            .SetInferDataType(InferDataTypeFunc);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .SetTilingKey(optiling::TILING_KEY_ADD_FP16);
    }
};

REGISTER_OP(AddCustom);
}  // namespace ops
