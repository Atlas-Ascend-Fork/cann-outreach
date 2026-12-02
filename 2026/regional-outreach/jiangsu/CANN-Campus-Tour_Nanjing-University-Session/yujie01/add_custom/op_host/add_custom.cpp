#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"
#include <limits>

namespace {

bool Same2DShape(const gert::Shape &x, const gert::Shape &y)
{
    return x.GetDimNum() == 2 && y.GetDimNum() == 2 &&
           x.GetDim(0) == y.GetDim(0) && x.GetDim(1) == y.GetDim(1);
}

ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto *x = context->GetInputShape(0);
    const auto *y = context->GetInputShape(1);
    auto *z = context->GetOutputShape(0);
    if (x == nullptr || y == nullptr || z == nullptr || !Same2DShape(*x, *y)) {
        return ge::GRAPH_FAILED;
    }
    *z = *x;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 ||
        context->GetInputDataType(1) != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling(gert::TilingContext *context)
{
    const auto *x = context->GetInputShape(0);
    const auto *y = context->GetInputShape(1);
    if (x == nullptr || y == nullptr ||
        !Same2DShape(x->GetOriginShape(), y->GetOriginShape())) {
        return ge::GRAPH_FAILED;
    }
    const auto &shape = x->GetOriginShape();
    const int64_t rows = shape.GetDim(0);
    const int64_t cols = shape.GetDim(1);
    if (rows < 0 || cols < 0 ||
        (cols != 0 && rows > std::numeric_limits<int64_t>::max() / cols)) {
        return ge::GRAPH_FAILED;
    }

    auto *data = context->GetTilingData<AddCustomTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    data->elementCount = static_cast<uint64_t>(rows * cols);
    workspace[0] = 0;
    context->SetSimdNumBlocks(1);
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tiling).AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

} // namespace ops
