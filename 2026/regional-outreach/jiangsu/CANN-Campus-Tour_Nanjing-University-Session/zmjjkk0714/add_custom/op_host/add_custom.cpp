/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含三部分：
 *  1. namespace optiling : Tiling 函数，计算数据切分参数并下发到 Kernel 侧；
 *  2. namespace ge       : InferShape / InferDataType，推导输出 Shape 与数据类型；
 *  3. namespace ops      : 算子原型注册（输入 x、y，输出 z，float16 / ND）。
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t NUM_BLOCKS = 8;  // 参与计算的核数
const uint32_t TILE_NUM = 8;    // 每个核上数据分块数量

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 总元素个数：2 维 Shape [N2, N1] -> N2 * N1
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;  // 本算子不需要额外 workspace

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    // 逐元素加法：输出 Shape 与输入 x 一致
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // 输出数据类型与输入 x 一致
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：2 维 [N2, N1]，float16，ND 格式
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：与 x 同 Shape、同类型、同格式
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：与 x 同 Shape、同类型、同格式
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")   // 请按实际 AI 处理器型号调整，
            .AddConfig("ascend910b3")  // 与 CMake 中 ASCEND_SOC_SERIES 保持一致
            .AddConfig("ascend310p");
    }
};

// 注册算子原型
OP_ADD(AddCustom);
} // namespace ops
