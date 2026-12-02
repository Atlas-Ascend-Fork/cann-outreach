/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含三部分内容：
 *  - namespace optiling：Tiling 函数，负责计算并填充 Tiling 参数；
 *  - namespace ge：InferShape / InferDataType，仅在算子入 GE 图（图模式）时使用；
 *  - namespace ops：算子原型注册，声明输入/输出、数据类型、格式，并绑定 Tiling
 *    函数与目标昇腾设备。
 */

#include "add_custom_tiling.h"

#include "register/op_def_registry.h"

namespace optiling {
// 本算子启动的 AI Core 数量。取较小值以保证跨设备可移植性；
// 在支持更多核的设备上可适当调大以提升并行度。
constexpr uint32_t NUM_BLOCKS = 8;

/**
 * @brief add_custom 的 Tiling 函数。
 *
 * 将输入张量的元素总数写入共享的 AddCustomTilingData，并请求 NUM_BLOCKS 个
 * AI Core。Kernel 侧据此把数据均匀切分到各个核上。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 第一个输入张量的元素总数（N2 * N1）。
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;

    // 本算子无需额外的 workspace。
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
/**
 * @brief Shape 推导：输出 z 与输入 x 形状相同（z = x + y）。
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：输出 z 与输入 x 数据类型相同。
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
 * @class AddCustom
 * @brief add_custom 算子原型（z = x + y）。
 *
 * 输入  x, y : float16, ND, 2-D [N2, N1]
 * 输出  z    : float16, ND, 与 x 形状相同
 *
 * 说明：CANN 约定算子类型（OpType）使用大驼峰命名（AddCustom），其对应的
 * Kernel 入口函数与文件名为蛇形命名（add_custom）。
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // Shape / 数据类型推导（仅图模式使用）。
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            // TODO: 请将 "ascend910b" 修改为你的昇腾设备系列，需与 CMake 中
            // ASCEND_SOC_SERIES 以及 build.sh 的 -s 参数保持一致。
            .AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);
}  // namespace ops
