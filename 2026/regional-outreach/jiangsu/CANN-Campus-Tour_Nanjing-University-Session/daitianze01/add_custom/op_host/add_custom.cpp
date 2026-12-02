#include "../op_kernel/add_custom_tiling.h"

#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

// 调度参数：使用 1 个 AI Core，每核数据分 8 块（配合双缓冲流水）。
// 约束：totalLength 需能被 BLOCK_DIM * BUFFER_NUM * TILE_NUM（即 16）整除，
// 例如 [16, 512]、[32, 1024] 等二维 shape 均满足。
const uint32_t BLOCK_DIM = 1;
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 从输入 x 的原始 shape 累乘得到总数据量（ND 格式，二维 [N2, N1]）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    context->SetBlockDim(BLOCK_DIM);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// shape 推导：z 与输入 x、y 同 shape
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 数据类型推导：z 与输入数据类型一致（float16）
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 原型定义：z = x + y，均为 float16 / ND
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

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            // 构建目标：与顶层 CMakeLists.txt 中 ASCEND_SOC_SERIES 保持一致
            .AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);
}  // namespace ops
