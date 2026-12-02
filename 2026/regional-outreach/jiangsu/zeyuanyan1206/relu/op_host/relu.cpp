#include "relu_tiling.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops {

// 输出 shape 与输入一致（逐元素算子）
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 输出 dtype 与输入一致：float16
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

class ReluOp : public OpDef {
public:
    explicit ReluOp(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeContextFunc(InferShape))
            .SetInferDataType(ge::SimpleInferDataTypeFunc(InferDataType));
    }
};
OP_ADD(ReluOp);
} // namespace ops

namespace optiling {

// UB 内固定切 8 片；tileLength 需为 16 的倍数（DataCopy 32B 对齐要求）
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 4 维 shape [N4, N3, N2, N1] 的元素总数
    uint32_t totalLength = 1;
    auto shape = xShape->GetStorageShape();
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(shape.GetDim(i));
    }

    ReluTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);

    context->SetBlockDim(1); // 单核处理，足够覆盖逐元素算子
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
IMPL_OP(Relu).Tiling(optiling::TilingFunc);
} // namespace ops
