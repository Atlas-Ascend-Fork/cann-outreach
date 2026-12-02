/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现（Ascend C 自定义算子）
 *
 * 算子功能：z = x + y（逐元素加法）。
 * x、y、z 均为 float16、2 维 [N2, N1]、ND 格式。
 *
 * 本文件包含三部分内容：
 *   1. namespace optiling：Tiling 函数（计算并写入 TilingData）
 *   2. namespace ge      ：InferShape / InferDataType（shape 与 dtype 推导）
 *   3. namespace ops     ：算子原型（OpDef）注册
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// AI Core 数量（每个 AI Core 负责处理一部分数据）
const uint32_t NUM_BLOCKS = 8;
// 每个 AI Core 上的数据分块数
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 总计算数据量 = 输入张量 x 的元素总数（N2 * N1）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 设置 AI Core 数量
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 填充 Tiling 数据
    AddCustomTilingData* tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // add_custom 无需 workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 输出 shape 与输入 shape 一致（逐元素运算，形状不变）
static graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出 dtype 与输入 dtype 一致（float16）
static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 算子原型定义与注册
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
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

        this->SetInferShape(ge::InferShape)
             .SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            // 构建目标需与 CMake 的 ASCEND_SOC_SERIES 保持一致
            .AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
}  // namespace ops
