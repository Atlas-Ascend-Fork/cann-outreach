/**
 * AddCustom 算子 Host 侧实现：
 *   1. optiling 命名空间：Tiling 函数（计算调度参数）
 *   2. ge 命名空间：InferShape / InferDataType 推导函数
 *   3. ops 命名空间：算子原型注册（OpDef）
 *
 * 算子定义：z = x + y
 *   输入 x、y：float16，ND 格式，2 维 [N2, N1]，shape 一致
 *   输出 z  ：float16，ND 格式，shape 与输入一致
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// ⚠️ NUM_BLOCKS / TILE_NUM 必须与 Kernel 侧的 BUFFER_NUM / STATIC_TILE_LENGTH
//    配套：totalLength = NUM_BLOCKS * TILE_NUM * BUFFER_NUM * STATIC_TILE_LENGTH
//    默认 8 * 8 * 2 * 128 = 16384，即调用时总元素数需为 16384（如 shape [8, 2048]）。
const uint32_t NUM_BLOCKS = 8;
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 总计算数据量 = N2 * N1（x、y shape 一致，取输入 0 的 shape 即可）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // 启动的 AI Core 数量（多核切分的第一级）
    context->SetSimdNumBlocks(NUM_BLOCKS);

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
// 输出 shape = 输入 shape（逐元素算子）
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出 dtype = 输入 dtype
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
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

        // 关联 shape / dtype 推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数，并注册本算子支持的 AI 处理器系列
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascendxxx");  // ⚠️ 请替换为实际构建目标（如 Ascend910B），与 CMake 的 ASCEND_SOC_SERIES 保持一致
    }
};
// 结束算子注册
OP_ADD(AddCustom);
}  // namespace ops
