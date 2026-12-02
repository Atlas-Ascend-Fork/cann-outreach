/**
 * @file relu.cpp
 * @brief Relu算子 Host侧实现：算子原型注册、Shape/DataType推导、Tiling实现。
 *
 * 算子原型：Relu(x) -> y
 *  - x: 输入，4维 [N4, N3, N2, N1]，float16，ND
 *  - y: 输出，shape/dtype/format与x一致
 */
#include "../op_kernel/relu_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 启动的AI核（SIMD Block）数量，不得超过目标芯片的AI核数
constexpr uint32_t NUM_BLOCKS = 8;
// 单块处理元素个数（fp16下为2KB），必须 <= Kernel侧 MAX_TILE_LENGTH
constexpr uint32_t TILE_LENGTH = 1024;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入x的总元素个数（ND格式为一维连续排布，直接相乘各维即可）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 设置核函数启动的Block数
    context->SetSimdNumBlocks(NUM_BLOCKS);

    ReluTilingData *tiling = context->GetTilingData<ReluTilingData>();
    tiling->totalLength = static_cast<int64_t>(totalLength);
    tiling->tileLength = TILE_LENGTH;

    // 本算子不需要设备侧临时内存，workspace大小为0
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    // 输出shape与输入完全一致（逐元素算子）
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // 输出dtype与输入一致
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Relu : public OpDef {
public:
    explicit Relu(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // AI处理器系列，需与顶层CMakeLists的ASCEND_SOC_SERIES一致
    }
};
OP_ADD(Relu);
}  // namespace ops
