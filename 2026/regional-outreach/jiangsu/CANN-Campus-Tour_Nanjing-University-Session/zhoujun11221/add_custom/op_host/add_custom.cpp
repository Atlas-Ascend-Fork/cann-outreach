#include "add_custom_tiling.h"
#include "register/op_def.h"
#include "register/tiling_registry.h"

namespace {
constexpr uint32_t TILE_NUM_DEFAULT = 8;

// 推导输出 shape：z 与 x 同形状
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 计算 tiling 并下发到 kernel
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t totalLength = xShape->GetStorageShape().GetShapeSize();

    // 单个 AI Core 内分块处理；块间并行度取平台核数
    uint32_t tileNum = TILE_NUM_DEFAULT;
    uint32_t coreNum = (totalLength + TILE_NUM_DEFAULT - 1) / TILE_NUM_DEFAULT;

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingDataPointer(), context->GetRawTilingDataCap());
    context->SetRawTilingData(context->GetRawTilingDataPointer(), tiling.GetDataSize());
    context->SetTilingKey(1);
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 算子定义：z = x + y，float16，ND 格式，2 维 [N2, N1]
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

        this->InferShape(InferShapeFunc);
        this->AICore().SetTiling(TilingFunc);
        this->AICore().AddConfig("ascend910");
        this->AICore().AddConfig("ascend310p");
    }
};

OP_ADD(AddCustom);
} // namespace ops
