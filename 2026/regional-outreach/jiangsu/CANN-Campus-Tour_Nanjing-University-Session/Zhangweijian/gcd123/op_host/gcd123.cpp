// Gcd123 Host 侧：Tiling、shape 推导、dtype 推导、算子原型注册
#include "../op_kernel/gcd123_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

constexpr uint32_t NUM_BLOCKS = 8; // 启动的 AI Core 数，可按实际情况调整

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    Gcd123TilingData *tiling = context->GetTilingData<Gcd123TilingData>();

    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    const gert::Shape *outShape = context->GetOutputShape(0);

    uint64_t totalOut = 1;
    for (int32_t d = 0; d < 4; d++) {
        tiling->selfShape[d] = (uint32_t)selfShape->GetDim(d);
        tiling->otherShape[d] = (uint32_t)otherShape->GetDim(d);
        tiling->outShape[d] = (uint32_t)outShape->GetDim(d);
        totalOut *= (uint64_t)outShape->GetDim(d);
    }
    tiling->totalOut = totalOut;

    context->SetBlockDim(NUM_BLOCKS);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *self = context->GetInputShape(0);
    const gert::Shape *other = context->GetInputShape(1);
    gert::Shape *out = context->GetOutputShape(0);

    if (self->GetDimNum() != 4 || other->GetDimNum() != 4) {
        return GRAPH_FAILED;
    }

    // 4 维逐维 broadcast：两维相等取该值；其一为 1 取另一维；否则不满足 broadcast 关系
    out->SetDimNum(4);
    for (size_t d = 0; d < 4; d++) {
        int64_t a = self->GetDim(d);
        int64_t b = other->GetDim(d);
        if (a == b) {
            out->SetDim(d, a);
        } else if (a == 1) {
            out->SetDim(d, b);
        } else if (b == 1) {
            out->SetDim(d, a);
        } else {
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b1"); // 按实际 SoC 型号修改，如 ascend910b / ascend310p
    }
};

OP_ADD(Gcd123);

} // namespace ops
