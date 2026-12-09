/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现（完整三部分）
 *
 *   1. namespace optiling — Tiling 函数：计算 totalLength / tileNum 并写入 TilingData
 *   2. namespace ge       — InferShape / InferDataType 推导函数
 *   3. namespace ops      — 算子原型注册（OpDef）
 *
 * 注意：AddConfig("ascend910b") 必须与顶层 CMakeLists.txt 的 ASCEND_SOC_SERIES 一致，
 * 请替换为实际 AI 处理器型号系列（如 ascend310b）。
 */
#include <cstddef>
#include <cstdint>
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t NUM_BLOCKS = 8;  // 参与计算的 AI Core（向量 block）数
const uint32_t TILE_NUM = 8;    // 每个核上的数据分块数

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 2 维 ND [N2, N1] 格式下数据连续存放，总元素数 = N2 * N1
    uint32_t totalLength = static_cast<uint32_t>(
        context->GetInputShape(0)->GetOriginShape().GetShapeSize());

    // kernel 内部向上取整并处理尾部，任意 2D shape 均支持
    context->SetSimdNumBlocks(NUM_BLOCKS);
    // 注意：旧版 CANN 中该 API 可能为 context->SetBlockDim(NUM_BLOCKS)

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;  // 本算子不使用 workspace

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// z 的 shape = x 的 shape（逐元素算子，输出与输入同形状）
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// z 的数据类型 = x 的数据类型
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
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
            .AddConfig("ascend910b");  // 替换为实际 AI 处理器型号系列，与 CMake 保持一致
    }
};
OP_ADD(AddCustom);
} // namespace ops
