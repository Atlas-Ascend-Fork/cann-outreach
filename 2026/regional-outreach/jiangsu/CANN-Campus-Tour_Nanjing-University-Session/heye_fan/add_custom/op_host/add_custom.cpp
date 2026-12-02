/**
 * add_custom 算子 Host 侧实现
 * 包含：Tiling 切分函数、Shape 推导、数据类型推导、算子注册
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

// 数据规模与切分参数：8 核并行，每核 2048 个元素，分 8 次循环
constexpr int32_t TOTAL_LENGTH = 8 * 2048;
constexpr int32_t USE_CORE_NUM = 8;
constexpr int32_t TILE_NUM = 8;

namespace optiling {

// Tiling 函数：计算核数与数据切分，序列化后下发给 Kernel
static graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    const uint32_t blockDim = USE_CORE_NUM;
    const uint32_t totalLength = TOTAL_LENGTH;
    const uint32_t tileNum = TILE_NUM;

    context->SetBlockDim(blockDim);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

// Shape 推导：z 与 x 同形（二维 [N2, N1]）
static graphStatus InferShapeForAddCustom(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 数据类型推导：z 为 float16
static ge::graphStatus InferDataTypeForAddCustom(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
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

        this->SetInferShape(ge::InferShapeForAddCustom);
        this->SetInferDataType(ge::InferDataTypeForAddCustom);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

} // namespace ops
