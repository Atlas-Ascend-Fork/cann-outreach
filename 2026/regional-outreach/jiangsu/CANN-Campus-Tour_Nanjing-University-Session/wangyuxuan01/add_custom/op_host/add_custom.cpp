#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

using namespace ge;

namespace optiling {

// tiling 参数：8 个核，每个核内部再分 8 次循环
const uint32_t BLOCK_DIM = 8;
const uint32_t TILE_NUM = 8;

// Tiling 函数：根据输入 shape 计算切分参数
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    AddCustomTilingData tiling;

    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (int i = 0; i < x1Shape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= x1Shape->GetStorageShape().GetDim(i);
    }

    context->SetBlockDim(BLOCK_DIM);

    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// shape 推导：z 与输入 x 同 shape
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导：输出为 float16
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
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
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend310b");
    }
};

OP_ADD(AddCustom);

IMPL_OP(AddCustom)
    .InferShape(ge::InferShape)
    .InferDataType(ge::InferDataType);
}  // namespace ops
