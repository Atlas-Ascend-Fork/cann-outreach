// Host 侧实现：算子原型注册 + shape 推导 + tiling 计算
#include <vector>

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

// 单块处理的元素个数（按 half 对齐到 128，便于 Vector 指令处理）
constexpr uint32_t TILE_SIZE = 128;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;

    const gert::Shape *xShape = context->GetInputShape(0)->GetStorageShape();
    uint32_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(xShape->GetDim(i));
    }

    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(TILE_SIZE);
    tiling.set_tailLength(totalLength % TILE_SIZE);

    // 数据量小，使用单核处理
    context->SetBlockDim(1);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace {

// shape 推导：z 与 x 同形，校验 x、y 均为 2 维 [N2, N1] 且同形
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    if (*xShape != *yShape) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

}  // namespace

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

        this->SetInferShape(InferShapeFunc);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
