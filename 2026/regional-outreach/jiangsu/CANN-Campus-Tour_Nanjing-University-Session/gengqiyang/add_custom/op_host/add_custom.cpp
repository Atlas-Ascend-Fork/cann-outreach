/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含三部分：
 *   1. namespace optiling —— Tiling 函数：计算并填充 AddCustomTilingData；
 *   2. namespace ge       —— InferShape / InferDataType 推导函数；
 *   3. namespace ops      —— 算子原型（OpDef）注册。
 *
 * 算子规格：
 *   - 输入 x、y：DT_FLOAT16，FORMAT_ND，2D shape [N2, N1]
 *   - 输出 z  ：DT_FLOAT16，FORMAT_ND，2D shape [N2, N1]
 *   - 计算：z = x + y（逐元素加法）
 *
 * 注意：AddConfig 中的 AI 处理器系列必须与 CMake 中的 ASCEND_SOC_SERIES 保持一致，
 *       请按实际硬件修改（常见取值：ascend910b / ascend910 / ascend310b / ascend310p 等）。
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 与 Kernel 侧 BUFFER_NUM=2、STATIC_TILE_LENGTH=128 配套的调度常量：
// 要求 totalLength = NUM_BLOCKS * TILE_NUM * BUFFER_NUM * STATIC_TILE_LENGTH = 16384
const uint32_t NUM_BLOCKS = 8;  // 启用的 AI Core（核）数量
const uint32_t TILE_NUM = 8;    // 每核数据切块个数

/**
 * @brief Tiling 函数：由图引擎在调度算子时调用，填充 Tiling 数据
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入 x 的元素总数（2D shape 为 N2 * N1）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不使用 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
/**
 * @brief 输出 shape 推导：逐元素加法，输出 shape 与输入 x 一致
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 输出数据类型推导：输出 dtype 与输入 x 一致（float16）
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
/**
 * @brief 算子原型定义与注册
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：必填，float16，ND
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y：必填，float16，ND
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z：必填，float16，ND
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            // ascend910b 请修改为对应的 AI 处理器系列，与 CMake 的 ASCEND_SOC_SERIES 保持一致
            .AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
}  // namespace ops
