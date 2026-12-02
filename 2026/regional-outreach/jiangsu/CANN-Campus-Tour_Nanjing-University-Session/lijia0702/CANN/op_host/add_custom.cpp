/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含三部分：
 *   1. optiling::TilingFunc   —— Tiling 实现，计算调度信息并写入 TilingData
 *   2. ge::InferShape / ge::InferDataType —— 形状/数据类型推导
 *   3. ops::AddCustom         —— 算子原型注册（输入输出定义、数据类型、格式）
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t NUM_BLOCKS = 8; // 参与计算的 AI Core 核数
const uint32_t TILE_NUM = 8;   // 每个核上数据分块数

/**
 * Tiling 函数：由框架在 Host 侧调用
 * 通过上下文获取输入 shape，计算总数据量，写入 TilingData
 *
 * 约束：输入总元素数需满足 totalLength / NUM_BLOCKS / TILE_NUM / BUFFER_NUM == STATIC_TILE_LENGTH，
 *       即 totalLength = 8 * 8 * 2 * 128 = 16384（与 Kernel 侧 BUFFER_NUM=2、STATIC_TILE_LENGTH=128 配套）
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入 x、y 形状相同，取输入 0 的总元素数作为总计算数据量
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 写入 TilingData（结构体无默认初值，需显式赋值）
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不需要额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
/**
 * 形状推导：输出 z 与输入 x 形状相同（2 维 [N2, N1]）
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * 数据类型推导：输出 z 与输入 x 数据类型相同（float16）
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
/**
 * add_custom 算子原型定义
 *   输入：x、y —— 2 维张量 [N2, N1]，float16，ND 格式
 *   输出：z —— 与 x 同形状、同类型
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
            .AddConfig("ascendxxx"); // ascendxxx 请修改为对应的 AI 处理器系列，与 CMake 的 ASCEND_SOC_SERIES 保持一致
    }
};
OP_ADD(AddCustom);
} // namespace ops
