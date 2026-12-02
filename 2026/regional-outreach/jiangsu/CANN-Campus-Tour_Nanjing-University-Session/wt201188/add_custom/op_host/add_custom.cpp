/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现：算子原型注册、shape/数据类型推导、Tiling 实现
 *
 * 算子功能：z = x + y，逐元素加法。
 * 输入输出：x、y、z 均为 2 维 [N2, N1]、float16、ND 格式张量。
 */

#include "add_custom_tiling.h"

#include "register/op_def_registry.h"

namespace optiling {

// 参与计算的 AI Core 数量（SIMD 核数）
const uint32_t NUM_BLOCKS = 8;
// 每个核上的数据分块个数
const uint32_t TILE_NUM = 8;

/**
 * @brief Tiling 实现：校验输入 shape，计算总数据量，填充 TilingData，设置核数与 workspace 大小
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);

    // 约束校验：x、y 必须为 2 维张量且形状一致（z = x + y）
    const auto &xOrigin = xShape->GetOriginShape();
    const auto &yOrigin = yShape->GetOriginShape();
    if (xOrigin.GetDimNum() != 2 || yOrigin.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < xOrigin.GetDimNum(); ++i) {
        if (xOrigin.GetDim(i) != yOrigin.GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    // 总计算数据量（元素个数）
    uint32_t totalLength = xOrigin.GetShapeSize();
    // 设置参与计算的核数
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 填充 Tiling 数据
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不需要 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {

/**
 * @brief shape 推导：输出 z 的 shape 与输入 x 相同
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：输出 z 的数据类型与输入 x 相同
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {

/**
 * @brief AddCustom 算子原型定义
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：必选，float16，ND 格式
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y：必选，float16，ND 格式
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z：必选，float16，ND 格式
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 关联 shape 推导与数据类型推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数，并注册算子支持的 AI 处理器型号
        // 注意：AddConfig 必须与顶层 CMakeLists.txt 中 ASCEND_SOC_SERIES 的取值保持一致
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

// 算子注册
OP_ADD(AddCustom);
}  // namespace ops
