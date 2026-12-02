/*
 * atanh_custom.cpp (host 侧)
 *
 * atanh 算子注册、shape/数据类型推导、Tiling 实现
 *   输入 x: fp16, ND, 4维 [N4, N3, N2, N1]
 *   输出 y: fp16, ND, 与 x 同 shape
 */

#include "../op_kernel/atanh_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8;  // 参与计算的 AI Core 数，可按芯片核数调优
const uint32_t TILE_NUM = 8;   // 每核切分的 tile 数

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 普通结构体的 tiling 用 GetTilingData 直接取指针
    AtanhCustomTilingData* tiling = context->GetTilingData<AtanhCustomTilingData>();
    // 4维 shape [N4, N3, N2, N1]，GetShapeSize() 直接返回元素总数
    tiling->totalLength = static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetShapeSize());
    tiling->tileNum = TILE_NUM;

    context->SetBlockDim(BLOCK_DIM);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;  // 输出 shape 与输入一致
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AtanhCustom : public OpDef {
public:
    explicit AtanhCustom(const char* name) : OpDef(name)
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

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 芯片平台需与 msopgen 生成时的 -c 参数一致（此处为 Ascend910B 系列）
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AtanhCustom);
}  // namespace ops
