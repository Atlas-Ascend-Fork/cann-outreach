/**
 * @file add_custom.cpp
 *
 * AddCustom 算子 Host 侧实现：
 *   - Tiling 实现（optiling::TilingFunc）
 *   - shape / 数据类型推导（ge::InferShape / ge::InferDataType）
 *   - 算子原型注册（ops::AddCustom）
 *
 * 算子：z = x + y，逐元素相加。
 * 输入 x / y：2 维 [N2, N1]，float16，ND；
 * 输出 z：与 x 同 shape / dtype / format。
 */

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

const uint32_t NUM_BLOCKS = 8;  // 参与计算的 AI 核数量
const uint32_t TILE_NUM = 8;    // 每个核上数据切分数量
// 注意：与 op_kernel/add_custom.cpp 中的 BUFFER_NUM、STATIC_TILE_LENGTH 配套，
// 输入总元素个数需等于 NUM_BLOCKS * TILE_NUM * BUFFER_NUM * STATIC_TILE_LENGTH = 16384。

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 1. 输入校验：2 维 [N2, N1]，且 x / y shape 一致
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2) {
        (ge::LogC) << "[AddCustom] Tiling failed: x/y must be 2D tensors (e.g. [N2, N1]).";
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 0; i < 2; ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            (ge::LogC) << "[AddCustom] Tiling failed: shape of x and y mismatch.";
            return ge::GRAPH_FAILED;
        }
    }

    // 2. 获取输入 x 的总元素个数，并设置参与计算的 AI 核数量
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetOriginShape().GetShapeSize());
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 3. 填充 Tiling 数据（结构体定义见 add_custom_tiling.h）
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 4. 本算子不需要额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    // 逐元素相加：输出 shape 等于输入 shape
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // 逐元素相加：输出 dtype 等于输入 dtype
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
        // 输入 x / y、输出 z：2 维 [N2, N1]，float16，ND
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 关联 shape / dtype 推导函数与 Tiling 函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 请修改为对应的 AI 处理器系列，与 CMake 的 ASCEND_SOC_SERIES 保持一致
    }
};

OP_ADD(AddCustom);
}  // namespace ops
