/**
 * @file add_custom.cpp
 * @brief AddCustom（add_custom）算子 Host 侧实现
 *
 * 包含三部分内容：
 *   1. namespace optiling：Tiling 实现 —— 计算传给 Kernel 的 TilingData 与参与计算的块数
 *   2. namespace ge：InferShape / InferDataType —— shape 与数据类型推导
 *   3. namespace ops：算子原型定义与注册（OpDef + OP_ADD）
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t NUM_BLOCKS = 8; // 参与计算的 block（AI Core）个数
const uint32_t TILE_NUM = 8;   // 每个 block 上的数据分块个数
// 注意：以上两个常量与 Kernel 侧的 BUFFER_NUM(=2)、STATIC_TILE_LENGTH(=128) 共同决定
// 数据规模约束：totalLength = 8 * 8 * 2 * 128 = 16384，修改任一常量需同步修改 Kernel 侧。

/**
 * @brief Tiling 实现：计算 TilingData 并指定参与计算的块数
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 总数据量 = 输入 x 的元素个数（x 与 y 形状相同）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // 指定参与计算的 block 数
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 将 Tiling 数据写入传给 Kernel 的缓冲区
    AddCustomTilingData* tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不需要 workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
/**
 * @brief Shape 推导：z 与 x 同 shape（2 维，如 [N2, N1]），且 x、y 必须同 shape
 */
static graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* yShape = context->GetInputShape(1);
    gert::Shape* zShape = context->GetOutputShape(0);
    // 逐元素加法要求两输入形状一致
    if (*xShape != *yShape) {
        GE_LOGE("AddCustom: input x and y must have the same shape");
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：z 与 x 同数据类型（float16）
 */
static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
/**
 * @brief 算子原型定义
 *
 * - 输入 x、y：必选（REQUIRED），float16，ND 格式
 * - 输出 z：必选（REQUIRED），float16，ND 格式
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        // AddCustom 算子的第一个输入
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // AddCustom 算子的第二个输入
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // AddCustom 算子的输出
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 Shape 推导与数据类型推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Tiling 实现，并注册算子支持的 AI 处理器型号
        this->AICore().SetTiling(optiling::TilingFunc)
            // TODO: 请替换为实际 AI 处理器型号（如 Ascend310P / Ascend910B1 / Ascend910B3 等），
            // 需与 CMakeLists.txt 顶层的 ASCEND_SOC_SERIES 保持一致
            .AddConfig("ascendxxx");
    }
};
// 算子原型注册
OP_ADD(AddCustom);
} // namespace ops
