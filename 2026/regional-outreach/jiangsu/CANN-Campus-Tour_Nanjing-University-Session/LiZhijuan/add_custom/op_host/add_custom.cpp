/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现：算子原型注册、shape 推导、Tiling 实现
 */
#include "add_custom_tiling.h"
#include "register/op_def.h"
#include "tiling/tiling_context.h"

namespace optiling {
constexpr uint32_t MAX_BLOCK_DIM = 8;        // 最大并行核数
constexpr uint32_t MIN_TASK_PER_CORE = 4096; // 每核至少处理的元素个数

// Tiling 实现：根据输入 shape 计算总元素个数与并行核数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    // 输入 x 为 2 维 [N2, N1]，ND 格式，取总元素个数
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 并行核数：数据量大时多核并行，最多 MAX_BLOCK_DIM 个核
    uint32_t blockDim = (totalLength + MIN_TASK_PER_CORE - 1) / MIN_TASK_PER_CORE;
    blockDim = (blockDim == 0) ? 1 : ((blockDim > MAX_BLOCK_DIM) ? MAX_BLOCK_DIM : blockDim);

    tiling.set_totalLength(totalLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(blockDim);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：2 维 [N2, N1]，float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：2 维 [N2, N1]，float16，ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：与输入同 shape、同类型
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 逐元素加法：输出 shape 与输入 shape 相同
        this->SetInferShape(ge::InferShape);
        // 关联 Tiling 函数
        this->AICore().SetTiling(optiling::TilingFunc);
        // 注册支持的 AI 处理器型号（按实际设备修改，如 ascend910b / ascend310p）
        this->AICore().AddConfig("ascend910b");
    }
};
// 结束算子注册
OP_ADD(AddCustom);
} // namespace ops
