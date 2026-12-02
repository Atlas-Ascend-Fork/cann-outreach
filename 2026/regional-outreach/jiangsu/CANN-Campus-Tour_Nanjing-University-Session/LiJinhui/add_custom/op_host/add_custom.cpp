#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace {

constexpr uint32_t BLOCK_DIM = 1;  // 单核执行
constexpr uint32_t TILE_NUM = 8;   // 每核循环次数

// 根据输入张量大小填充 tiling 数据
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetStorageShape().GetShapeSize());

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);

    context->SetBlockDim(BLOCK_DIM);
    tiling.SaveToBuffer(context->GetRawTilingDataPointer(), context->GetRawTilingDataSize());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);

    return ge::GRAPH_SUCCESS;
}

// 形状推导：z 与 x 同形（x、y 同形执行逐元素加法）
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {

class AddCustomOp : public OpDef {
public:
    AddCustomOp() : OpDef("AddCustom")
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

        this->SetInferShapeFn([](gert::InferShapeContext *context) -> ge::graphStatus {
            return InferShapeFunc(context);
        });

        this->AICore()
            .SetTiling([](gert::TilingContext *context) -> ge::graphStatus {
                return TilingFunc(context);
            })
            .SetTileNum(BLOCK_DIM);
    }
};

OP_ADD(AddCustomOp);

} // namespace ops
