#include "../op_kernel/leaky_relu_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    constexpr uint32_t cores = 8;
    constexpr uint32_t tile = 2048;
    const auto *input = context->GetInputShape(0);
    const auto *attrs = context->GetAttrs();
    auto *tiling = context->GetTilingData<LeakyReluCustomTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!input || !attrs || !tiling || !workspace) {
        return ge::GRAPH_FAILED;
    }
    const float *a = attrs->GetAttrPointer<float>(0);
    const auto size = input->GetStorageShape().GetShapeSize();
    // 等长分块，拒绝不能整分的输入，避免遗漏尾部数据。
    if (!a || *a == 0.0f || size <= 0 || size > 0xffffffffLL || size % (cores * tile) != 0) {
        return ge::GRAPH_FAILED;
    }
    tiling->size = static_cast<uint32_t>(size);
    tiling->blockLength = tiling->size / cores;
    tiling->tileLength = tile;
    tiling->a = *a;
    context->SetBlockDim(cores);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class LeakyReluCustom : public OpDef {
public:
    explicit LeakyReluCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("a").Float();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(LeakyReluCustom);
}
