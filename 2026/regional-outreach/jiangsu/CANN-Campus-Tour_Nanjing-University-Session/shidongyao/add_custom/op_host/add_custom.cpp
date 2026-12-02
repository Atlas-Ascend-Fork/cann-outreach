#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

// 基础 Tiling 参数：单次搬入/搬出的元素个数
constexpr uint32_t TILE_LENGTH = 4096;

// 形状推导：z 与 x 同形同型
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

// Tiling 计算函数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    context->SetBlockDim(1); // 单核即可完成逐元素加法，按需可扩展为多核切分

    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = 1;
    const gert::Shape &shape = xShape->GetStorageShape();
    for (uint32_t i = 0; i < shape.GetDimNum(); ++i) {
        totalLength *= shape.GetDim(i);
    }

    // tileNum：把 totalLength 按 2 * TILE_LENGTH 为一轮（double buffer）向上取整
    uint32_t roundLength = TILE_LENGTH * 2; // double buffer 下每轮处理 tileLength * BUFFER_NUM 个元素
    uint32_t tileNum = (totalLength + roundLength - 1) / roundLength;
    if (tileNum == 0) {
        tileNum = 1;
    }

    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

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
        this->SetTiling(TilingFunc);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true);
        aicoreConfig.DtypeSupport({{ge::DT_FLOAT16, ge::FORMAT_ND}});
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910", aicoreConfig);
    }
};

OP_ADD(AddCustom);
