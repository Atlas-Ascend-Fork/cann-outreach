/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Host 侧实现
 *
 * 包含三部分内容：
 *   1) namespace optiling —— Tiling 函数：计算并下发 Kernel 运行参数；
 *   2) namespace ge       —— InferShape / InferDataType：输出张量推导；
 *   3) namespace ops      —— 算子原型注册（OpDef + OP_ADD）。
 *
 * 算子功能：对两个 2 维 [N2, N1]、float16、ND 格式的输入张量 x、y 执行
 * 逐元素加法，输出同形状、同类型的张量 z，即 z = x + y。
 */
#include "add_custom_tiling.h"

#include "register/op_def_registry.h"

namespace optiling {
const uint32_t NUM_BLOCKS = 8;  // 参与计算的 AIV（Vector）核数
const uint32_t TILE_NUM = 8;    // 每个核上总计算数据的分块数量

/**
 * Tiling 函数：根据输入 shape 计算 TilingData 并写入 Tiling 上下文。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 总元素个数 = 输入 x shape 各维之积（2 维 [N2, N1] -> N2 * N1）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 本算子采用矢量（SIMD）编程范式，指定参与计算的 AIV 核数
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 填充并下发 Tiling 数据（Kernel 侧通过 GET_TILING_DATA 读取）
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子无需 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
/**
 * Shape 推导：输出 z 的 shape 与输入 x 相同（[N2, N1]）
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * 数据类型推导：输出 z 的数据类型与输入 x 相同（float16）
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
 * add_custom 算子原型定义与注册
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：必选输入，float16，ND 格式
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y：必选输入，float16，ND 格式
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z：必选输出，float16，ND 格式
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 关联 shape 推导与数据类型推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // 关联 Tiling 函数，并注册算子支持的 AI 处理器型号。
        // 注意：AddConfig 的型号必须与顶层 CMakeLists.txt 中 ASCEND_SOC_SERIES 一致；
        // 更换硬件时请两处同步修改（如 ascend310p1、ascend910a 等，以所装 CANN
        // 版本支持范围为准）。
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

// 结束算子注册
OP_ADD(AddCustom);
}  // namespace ops
