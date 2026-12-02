/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现：Tiling 函数、Shape/DataType 推断、算子原型注册。
 *
 * 算子功能: z = x + y（逐元素加法）
 * 数据类型: float16    数据格式: ND    Shape: 2D [N2, N1]
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
constexpr uint32_t TILE_LENGTH = 1024;  // 流水线分块元素数，须为 16 的倍数（half 向量单元对齐）

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    uint64_t totalLength = xShape->GetOriginShape().GetShapeSize();
    uint32_t coreNum = context->GetAICoreNum();
    context->SetAICoreNumBlocks(coreNum);  // 显式使用全部 AI Core，与 Kernel 侧 GetBlockNum() 一致

    // 每个非尾部核的基础数据长度：先均分，再向上取整到 16 元素对齐，
    // 保证各核 GM 起始地址（coreCount * blockIdx）按 half 向量单元对齐；
    // 尾部余数由最后一个参与计算的核兜底处理（见 op_kernel/add_custom.cpp）。
    uint32_t coreCount = static_cast<uint32_t>((totalLength + coreNum - 1) / coreNum);
    coreCount = (coreCount + 15) / 16 * 16;

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->coreCount = coreCount;
    tiling->tileLength = TILE_LENGTH;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;  // 本算子不需要额外 Workspace

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    // 输出 shape 与输入 x 相同（逐元素运算）
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // 输出 dtype 与输入 x 相同（float16）
    auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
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
            .AddConfig("Ascend910B");  // 昇腾 AI 处理器系列，请替换为实际型号，与 CMakePresets.json 保持一致
    }
};
OP_ADD(AddCustom);
}  // namespace ops
