/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：算子原型注册、shape 推导、Tiling 实现
 *
 * 算子功能：z = x + y，x / y / z 均为 2 维 [N2, N1]、float16、ND 格式的张量。
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

// 每次搬运/计算的元素个数，必须与 Kernel 侧 TILE_LENGTH 保持一致
constexpr uint32_t TILE_LENGTH = 128;
// 参与计算的最大核数（Ascend 910B 为 32 个 AI Core）
constexpr uint32_t MAX_BLOCK_NUM = 32;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetOriginShape().GetShapeSize());

    if (totalLength == 0) {
        GELOGW("add_custom: input tensor is empty.");
        return ge::GRAPH_FAILED;
    }

    // 参与计算的核数：每个核至少分得一个块（TILE_LENGTH），最多 MAX_BLOCK_NUM 个核
    uint32_t blockNum = (totalLength + TILE_LENGTH - 1) / TILE_LENGTH;
    if (blockNum > MAX_BLOCK_NUM) {
        blockNum = MAX_BLOCK_NUM;
    }

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->blockNum = blockNum;

    context->SetSimdNumBlocks(blockNum);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);

    // add_custom 仅支持 2 维 [N2, N1] 输入，且 x 与 y 必须同 shape
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2 ||
        xShape->GetDimSize(0) != yShape->GetDimSize(0) || xShape->GetDimSize(1) != yShape->GetDimSize(1)) {
        GELOGW("add_custom: x and y must be 2D tensors of the same shape [N2, N1].");
        return ge::GRAPH_FAILED;
    }

    // 输出 shape 等于输入 shape
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：必选，float16，ND 格式
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：必选，float16，ND 格式
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：必选，float16，ND 格式
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 shape 推导与数据类型推导函数
        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        // 关联 Tiling 函数，并注册算子支持的 AI 处理器型号
        // 请按实际芯片修改，与顶层 CMakeLists.txt 的 ASCEND_SOC_SERIES 保持一致
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

// 结束算子注册
OP_ADD(AddCustom);

} // namespace ops
