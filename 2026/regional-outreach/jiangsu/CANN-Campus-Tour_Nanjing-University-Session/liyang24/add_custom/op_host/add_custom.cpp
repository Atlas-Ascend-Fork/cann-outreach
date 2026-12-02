/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 算子功能: z = x + y（逐元素加法）
 * 输入/输出: 2D float16 ND 张量，例如 shape [8, 2048]
 *
 * 本文件包含三部分:
 *   1. optiling::TilingFunc          —— Tiling 切分函数（AI Core 数量、TilingData）
 *   2. ge::InferShape / InferDataType —— Shape 与数据类型推断
 *   3. ops::AddCustom                —— 算子原型（OpDef）注册
 */

#include <cstddef>
#include <cstdint>

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

const uint32_t NUM_BLOCKS = 8; // 使用的 AI Core（Block）数量
const uint32_t TILE_NUM = 8;   // 每个 Block 内总分块数量

/**
 * @brief Tiling 函数：计算切分参数并写回 TilingData
 *
 * 数据规模约束（与 Kernel 侧配套）:
 *   总元素数 = NUM_BLOCKS × TILE_NUM × BUFFER_NUM × STATIC_TILE_LENGTH
 *            = 8 × 8 × 2 × 128 = 16384
 *   例如 shape [8, 2048]、[16, 1024]、[64, 256] 等。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. 读取输入 x 的总元素数
    const uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 2. 设置 Block（AI Core）数量
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 3. 填写 TilingData，传递给 Kernel 侧
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 4. 本算子不需要额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

/**
 * @brief Shape 推断：输出 z 与输入 x 形状一致
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推断：输出 z 与输入 x 数据类型一致
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

/**
 * @brief add_custom 算子原型：输入 x、y，输出 z，均为 2D float16 ND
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
            .AddConfig("ascend910b"); // AI 处理器系列，需与 CMake 的 ASCEND_SOC_SERIES 保持一致
    }
};

// 注册算子
OP_ADD(AddCustom);

} // namespace ops
