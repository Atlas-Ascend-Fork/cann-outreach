/*
 * Relu 算子 Host 侧实现
 * 包含三部分：
 *   1. optiling::TilingFunc   —— Host侧Tiling函数，计算分块参数写入TilingData
 *   2. ge::InferShape / InferDataType —— 图模式下的输出shape/dtype推导
 *   3. ops::ReluCustom : OpDef —— 算子原型定义与注册
 */
#include "../op_kernel/relu_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8;   // 使用的核数
const uint32_t TILE_NUM = 8;    // 每个核内tile切分数

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 4维shape [N4,N3,N2,N1]逐元素计算，取总元素个数
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetBlockDim(BLOCK_DIM);

    ReluCustomTilingData *tiling = context->GetTilingData<ReluCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;  // 输出shape与输入相同
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class ReluCustom : public OpDef {
public:
    explicit ReluCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 按实际AI处理器型号修改
    }
};
OP_ADD(ReluCustom);
} // namespace ops
