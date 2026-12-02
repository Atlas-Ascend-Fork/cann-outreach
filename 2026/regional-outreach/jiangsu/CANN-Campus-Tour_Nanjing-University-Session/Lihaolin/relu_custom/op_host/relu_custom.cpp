#include "relu_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace ge {

// shape 推导：输入输出同 shape（4 维 ND），dtype 固定 float16
static graphStatus InferShapeFunc(ggraph::InferShapeContext *context)
{
    ggraph::TensorDesc desc = context->GetInputDesc(0);
    gshape::Shape shape = desc.GetShape();     // [N4, N3, N2, N1]
    desc.SetShape(shape);
    desc.SetOriginShape(shape);
    desc.SetDataType(DT_FLOAT16);
    desc.SetFormat(FORMAT_ND);
    context->SetOutputDesc(0, desc);
    return GRAPH_SUCCESS;
}

// tiling：按最后一个维度切 tile，单核顺序处理（可按需扩展多核）
static graphStatus TilingFunc(gtiling::TilingContext *context)
{
    gshape::Shape shape = context->GetInputShape(0);
    uint32_t dim0 = shape.GetDimNum() > 0 ? shape.GetDim(0) : 1;
    uint32_t dim1 = shape.GetDimNum() > 1 ? shape.GetDim(1) : 1;
    uint32_t dim2 = shape.GetDimNum() > 2 ? shape.GetDim(2) : 1;
    uint32_t dim3 = shape.GetDimNum() > 3 ? shape.GetDim(3) : 1;
    uint32_t total = dim0 * dim1 * dim2 * dim3;

    uint32_t tileLength = 8192;                       // half 元素：8192*2B=16KB UB buffer
    uint32_t tileNum = (total + tileLength - 1) / tileLength;

    context->SetTilingKey(1);
    context->SetBlockDim(1);

    ReluCustomTilingData tilingData;
    tilingData.set_total(total);
    tilingData.set_tileLength(tileLength);
    tilingData.set_tileNum(tileNum);
    tilingData.SaveToBuffer(context->GetRawTilingDataPointer(), context->GetRawTilingDataSize());
    context->SetRawTilingData(tilingData.GetDataSize());
    return GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class ReluCustom : public OpDef {
public:
    ReluCustom()
    {
        this->SetOpType("ReluCustom");
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .ValueDepend(NO_DEPEND);
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeFunc);
        this->SetTiling(ge::TilingFunc);
        this->AICore().SetTiling(ge::TilingFunc);
        this->AICore().AddConfig("ascend910b");   // 按实际硬件改为 ascend910 / ascend310p
    }
};

REGISTER_OP(ReluCustom);

} // namespace ops
