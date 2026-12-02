// ============================================================================
// Relu 算子 host 侧实现：算子原型定义、shape/类型推导、Tiling 实现
// ============================================================================
#include <cstdint>

#include "register/op_def_registry.h"
#include "operator/operator.h"
#include "operator/registry.h"
#include "tiling/platform.h"
#include "../op_kernel/relu_tiling.h"

// ----------------------------------------------------------------------------
// Shape 推导（算子入图场景使用）：输出 shape = 输入 shape（4 维 [N4, N3, N2, N1]）
// ----------------------------------------------------------------------------
namespace ge {
Status InferShape(const InferShapeContext &context)
{
    const TensorShape &xShape = context.GetInputShape(0);
    // 本算子仅支持 4 维输入
    if (xShape.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    context.SetOutputShape(0, xShape);
    return ge::SUCCESS;
}

// 类型推导（算子入图场景使用）：输出类型 = 输入类型（float16）
Status InferDataType(const InferDataTypeContext &context)
{
    DataType xType = context.GetInputDataType(0);
    if (xType != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context.SetOutputDataType(0, xType);
    return ge::SUCCESS;
}
}  // namespace ge

// ----------------------------------------------------------------------------
// Tiling 实现：计算数据切分参数并写入 TilingData
// ----------------------------------------------------------------------------
namespace optiling {
constexpr uint32_t BLOCK_DIM = 8;  // 参与计算的 AI Core 数量
constexpr uint32_t TILE_NUM = 8;   // 每个 AI Core 上数据切分的分块数

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. 获取待计算数据总元素数（输入 4 维 shape 各维之积）
    const auto *xTensor = context->GetInputTensor(0);
    if (xTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t shapeSize = xTensor->GetShapeSize();
    if (shapeSize <= 0 || shapeSize > static_cast<int64_t>(UINT32_MAX)) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = static_cast<uint32_t>(shapeSize);

    // 2. 获取并赋值 TilingData 结构体（需显式赋值所有成员）
    ReluTilingData *tiling = context->GetTilingData<ReluTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 3. 设置参与计算的核数
    context->SetBlockDim(BLOCK_DIM);

    // 4. 本算子无需 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

// ----------------------------------------------------------------------------
// 算子原型定义与注册
// ----------------------------------------------------------------------------
namespace ops {
class Relu : public OpDef {
public:
    Relu(const char *name) : OpDef(name)
    {
        // 输入：x，ND 格式，float16
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出：y，ND 格式，float16
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 如下 shape/datatype 推导函数仅在算子入图场景使用
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        // 请替换为实际的昇腾 AI 处理器型号（与 CMakePresets.json 中配置保持一致）
        this->AICore().AddConfig("ascendxxx");
    }
};
OP_ADD(Relu);
}  // namespace ops
