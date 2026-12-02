/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Host 侧实现：Tiling 计算、Shape/DataType 推导、算子原型注册
 *
 * 算子功能：z = x + y（逐元素加法）
 * 输入 x、y：2 维张量，shape [N2, N1]，float16，ND 格式
 * 输出 z    ：与输入同 shape、同 dtype、同 format
 *
 * Tiling 策略：
 *   - 固定 NUM_BLOCKS 个 AI Core 参与计算；
 *   - 每个 Core 处理 totalLength / NUM_BLOCKS 个元素，再按 tileNum 分块；
 *   - Kernel 侧每块处理 STATIC_TILE_LENGTH（128）个元素，双缓冲流水；
 *   - 因此输入总元素个数需满足：
 *       totalLength = NUM_BLOCKS * TILE_NUM * BUFFER_NUM * STATIC_TILE_LENGTH
 *                   = 8 * 8 * 2 * 128 = 16384（如 [8, 2048]、[64, 256]）。
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 参与计算的 AI Core 数量
const uint32_t NUM_BLOCKS = 8;
// 每个 AI Core 的数据分块数量
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 获取第一个输入的总元素个数
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // 设置启动的 AI Core 数量
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 写入 Tiling 数据（Kernel 侧通过 GET_TILING_DATA 读取）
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
// 输出 shape = 输入 x 的 shape（z 与 x 同 shape）
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出 dtype = 输入 x 的 dtype（z 与 x 同数据类型）
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 算子原型定义：算子类型采用大驼峰命名 AddCustom，
// 对应的核函数名与实现文件名为下划线命名 add_custom（CANN 命名规则）。
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：必选，float16，ND
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y：必选，float16，ND
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z：必选，float16，ND
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 关联图模式下的 Shape / DataType 推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Host 侧 Tiling 函数，并注册支持的 AI 处理器型号
        // （请替换为实际目标芯片，且与 CMake 中 ASCEND_SOC_SERIES 保持一致）
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
// 结束算子注册
OP_ADD(AddCustom);
}  // namespace ops
