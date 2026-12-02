/**
 * add_custom 算子 Host 侧实现：
 *   1. Tiling 实现（namespace optiling）
 *   2. Shape / 数据类型推导（namespace ge）
 *   3. 算子原型注册（namespace ops）
 *
 * 算子功能：z = x + y（逐元素加法）
 * 输入：x、y —— 二维 ND 张量 [N2, N1]，float16
 * 输出：z   —— 与输入同 shape、同 dtype，float16
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 参与计算的 AICore 核数（逻辑核数，按官方样例取 8；
// 分离架构下该值为启动的 Vector 实例数）
const uint32_t NUM_BLOCKS = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 二维 ND 张量 [N2, N1] 按一维 totalLength 个元素处理
    uint64_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // MTE2 搬运粒度为 32B（16 个 float16），总元素个数必须为 16 的整数倍
    if (totalLength == 0 || totalLength % 16 != 0) {
        return ge::GRAPH_FAILED;
    }

    // 设置核函数启动的核数
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 填充 TilingData（切分策略：总数据按 ADD_CUSTOM_TILE_LENGTH 元素分块，
    // 各核按核序号依次领取块；末块可能不足一个 tile）
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->totalBlockNum =
        static_cast<uint32_t>((totalLength + ADD_CUSTOM_TILE_LENGTH - 1) / ADD_CUSTOM_TILE_LENGTH);
    tiling->localBlockNum = (tiling->totalBlockNum + NUM_BLOCKS - 1) / NUM_BLOCKS;

    // 本算子不使用 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// 输出 shape 与输入 x 的 shape 一致
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出数据类型与输入 x 的数据类型一致
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
// 算子原型注册：算子类型 AddCustom，输入 x / y，输出 z，float16 + ND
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
            .AddConfig("ascend910b");  // 请替换为实际支持的 AI 处理器系列，与 CMake 的 ASCEND_SOC_SERIES 保持一致
    }
};
OP_ADD(AddCustom);
} // namespace ops
