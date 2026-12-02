#include <cstdint>
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace {
constexpr uint32_t kTileLength = 1024;
bool ValidShapes(const gert::Shape &x, const gert::Shape &y) {
    return x.GetDimNum() == 2 && y.GetDimNum() == 2 &&
           x.GetDim(0) == y.GetDim(0) && x.GetDim(1) == y.GetDim(1) &&
           x.GetDim(0) > 0 && x.GetDim(1) > 0;
}
}

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto &x = context->GetInputShape(0)->GetOriginShape();
    const auto &y = context->GetInputShape(1)->GetOriginShape();
    if (!ValidShapes(x, y)) return ge::GRAPH_FAILED;
    const int64_t count = x.GetShapeSize();
    if (count <= 0 || count > UINT32_MAX || count % 16 != 0) return ge::GRAPH_FAILED;
    AddCustomTilingData tiling;
    tiling.set_totalLength(static_cast<uint32_t>(count));
    tiling.set_tileLength(kTileLength);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *x = context->GetInputShape(0);
    const auto *y = context->GetInputShape(1);
    if (!ValidShapes(*x, *y)) return GRAPH_FAILED;
    *context->GetOutputShape(0) = *x;
    return GRAPH_SUCCESS;
}
}

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
}
