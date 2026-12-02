/**
 * @file atanh.cpp
 * @brief AscendC 自定义算子 atanh 的 Host 侧实现。
 *
 * 包含：Tiling 函数（数据切分参数计算与下发）、
 *       InferShape / InferDataType（形状与类型推导）、
 *       OpDef 算子原型注册。
 *
 * 算子规格：单输入 x、单输出 y；float16；Shape [N4, N3, N2, N1]；Format ND。
 */
#include "register/op_def_registry.h"

#include "../op_kernel/atanh_tiling.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8;  // 参与计算的核数
const uint32_t TILE_NUM = 8;   // 每个核内数据分块个数

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入为 4 维 [N4, N3, N2, N1]，逐元素算子，元素总数即各维之积
    const gert::StorageShape *inputShape = context->GetInputShape(0);
    const gert::Shape &shape = inputShape->GetOriginShape();
    int64_t totalLength = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalLength *= shape.GetDim(i);
    }

    context->SetBlockDim(BLOCK_DIM);

    AtanhTilingData *tiling = context->GetTilingData<AtanhTilingData>();
    tiling->totalLength = static_cast<uint64_t>(totalLength);
    tiling->tileNum = TILE_NUM;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Atanh);
}  // namespace ops
