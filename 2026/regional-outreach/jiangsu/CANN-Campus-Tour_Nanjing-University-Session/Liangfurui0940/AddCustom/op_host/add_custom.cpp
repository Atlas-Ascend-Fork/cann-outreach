/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现，包含三部分：
 *  1. 算子原型注册（OpDef）：输入 x/y、输出 z，float16，ND 格式
 *  2. Shape 推导：输出 z 与输入 x 同形状（限定 2 维 [N2, N1]）
 *  3. DataType 推导：输出 z 与输入 x 同类型（float16）
 *  4. Tiling：计算 totalLength（总元素数）与 tileNum（单核分块数），传给 Kernel
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
constexpr uint32_t NUM_BLOCKS = 8;  // 使用的 AI 向量核（AI Core）数量
constexpr uint32_t TILE_NUM = 8;    // 单核数据分块数量
// 注意：Kernel 侧还按 BUFFER_NUM = 2 做双缓冲细分，
// 因此要求 totalLength 能被 NUM_BLOCKS * TILE_NUM * BUFFER_NUM（= 128）整除，
// 且 totalLength / NUM_BLOCKS / TILE_NUM / BUFFER_NUM <= 2048（受 UB 容量约束）。

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    uint32_t totalLength =
        static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetShapeSize());
    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;  // 本算子不使用 workspace

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
/**
 * @brief Shape 推导：输出 z 与输入 x 形状相同
 * 本算子要求输入为 2 维张量 [N2, N1]，维度数不满足时推导失败
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 2) {
        // add_custom 要求 2 维输入 [N2, N1]
        return GRAPH_FAILED;
    }
    gert::Shape *zShape = context->GetOutputShape(0);
    if (zShape == nullptr) {
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief DataType 推导：输出 z 与输入 x 类型相同（float16）
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
/**
 * @brief add_custom 算子原型定义
 *
 * 功能：z = x + y（逐元素加法）
 * 输入：x、y —— float16，ND 格式，2 维 [N2, N1]
 * 输出：z   —— float16，ND 格式，与 x 同形状
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 请替换为实际的 AI 处理器系列，与 CMake 的 ASCEND_SOC_SERIES 保持一致
    }
};
OP_ADD(AddCustom);
} // namespace ops
