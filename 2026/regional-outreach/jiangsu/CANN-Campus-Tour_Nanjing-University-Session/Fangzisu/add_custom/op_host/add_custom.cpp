// =============================================================================
// add_custom 算子 - Host 侧实现
//
// 包含三部分内容：
//   1. namespace optiling : Tiling 函数（计算调度参数）
//   2. namespace ge       : InferShape / InferDataType（形状与数据类型推导）
//   3. namespace ops      : 算子原型注册（OpDef）
//
// 算子功能：z = x + y（逐元素加法），输入 x/y、输出 z 均为 2-D、float16、ND。
// =============================================================================
#include "register/op_def_registry.h"

#include "add_custom_tiling.h"

namespace optiling {
// 启动的 AI Core 数量（多核并行）。
constexpr uint32_t NUM_BLOCKS = 8;
// 每个核上的数据切块数量。
// 需与 Kernel 侧常量满足配套关系：
//   totalLength / NUM_BLOCKS / TILE_NUM / BUFFER_NUM == STATIC_TILE_LENGTH
// 默认配置下 totalLength == 16384（如 [8, 2048]）。
constexpr uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 总元素数 = 输入 x 各维之积（2-D [N2, N1] => N2 * N1）。
    uint32_t totalLength = static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetShapeSize());
    // 设置启动的 AI Core 数量。
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 将调度参数写入 Tiling 数据。
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // add_custom 无需额外 workspace。
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 形状推导：输出 z 与输入 x 同形状。
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导：输出 z 与输入 x 同数据类型。
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 算子原型注册：算子类型 AddCustom，输入 x/y，输出 z。
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入/输出：2-D、float16、ND 格式。
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 注册形状推导与数据类型推导。
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // 注册 Tiling 函数与目标 AI 处理器系列（需与 CMake 的 ASCEND_SOC_SERIES 一致）。
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("Ascend910B");
    }
};
OP_ADD(AddCustom);
}  // namespace ops
