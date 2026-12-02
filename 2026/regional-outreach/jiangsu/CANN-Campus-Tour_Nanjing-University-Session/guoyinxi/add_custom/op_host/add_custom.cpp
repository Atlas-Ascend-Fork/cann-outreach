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
        this->AICore().SetTiling(optiling::TILING_DATA_CLASS_NAME(AddCustom));
        this->AICore().AddConfig("ascend910b");
    }
};

REGISTER_OP(AddCustom);
}  // namespace ops

// 算子形状推导：z 的 shape 与 x、y 一致
static ge::graphStatus InferShapeFunc(g::InferenceContext *context)
{
    const g::Shape *xShape = context->GetInputShape(0);
    const g::Shape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != yShape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->GetDimNum(); ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    context->SetOutputShape(0, *xShape);
    return ge::GRAPH_SUCCESS;
}

// tiling 计算：将输入按核数切分
static ge::graphStatus TilingFunc(g::TilingContext *context)
{
    auto xShape = context->GetInputShape(0)->GetOriginShape();
    uint32_t totalLength = 1;
    for (auto dim : xShape.GetDims()) {
        totalLength *= dim;
    }

    // 简化处理：固定使用 8 个 AI Core，每核再分 8 片循环处理。
    // 本样例假设 totalLength 为 blockDim * tileNum 的整数倍。
    constexpr uint32_t BLOCK_DIM = 8;
    constexpr uint32_t TILE_NUM = 8;

    context->SetBlockDim(BLOCK_DIM);
    context->SetTilingKey(1);

    optiling::TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(AddCustom)
    .InferShape(InferShapeFunc)
    .Tiling(TilingFunc);
