/**
 * @file add_custom.cpp
 *
 * add_custom 算子 Host 侧实现，包含三部分内容：
 *   1. namespace optiling 中的 TilingFunc: Tiling 实现（计算并写入调度信息）
 *   2. namespace ge 中的 InferShape / InferDataType: Shape 推导与数据类型推导
 *   3. namespace ops 中的 AddCustom 类: 算子原型注册
 *
 * 算子功能: z = x + y，对两个输入张量逐元素相加。
 * 支持规格: 2 维 Shape [N2, N1]，数据类型 float16，数据格式 ND。
 */
#include <cstdint>

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

// 参与计算的 AI Core（向量 Block）数量，可按实际芯片调整
constexpr uint32_t NUM_BLOCKS = 8;

/**
 * @brief Tiling 函数: 计算输入张量总数据量并写入 TilingData
 * @param context Tiling 上下文
 * @return ge::GRAPH_SUCCESS 表示成功
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输入张量 x 的总数据量（元素个数）
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetOriginShape().GetShapeSize());

    // 设置参与计算的 AI Core 数量
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 写入 Tiling 数据
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = totalLength;

    // 本算子无需 workspace
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace != nullptr) {
        workspace[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * @brief Shape 推导: 输出 Shape 与输入 Shape 相同，且要求 x 与 y 的 Shape 一致
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }

    // x 与 y 必须具有相同的 Shape
    if (xShape->GetDimNum() != yShape->GetDimNum()) {
        return GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < xShape->GetDimNum(); i++) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return GRAPH_FAILED;
        }
    }

    // 输出 Shape 与输入 Shape 相同
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导: 输出数据类型与输入数据类型相同
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * @brief add_custom 算子原型注册
 *
 * 输入: x（float16, ND）、y（float16, ND）
 * 输出: z（float16, ND），z = x + y
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x: float16, ND
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y: float16, ND
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z: float16, ND
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 关联 Shape / 数据类型推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数并声明支持的 AI 处理器
        // 注意: AddConfig 的取值请替换为实际构建目标，
        //       需与根目录 CMakeLists.txt 中的 ASCEND_SOC_SERIES 保持一致
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
