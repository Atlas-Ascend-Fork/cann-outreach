/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含三部分内容：
 * 1. namespace optiling：Tiling 函数，计算数据在 AI Core 间的划分；
 * 2. namespace ge：InferShape / InferDataType 推导函数；
 * 3. namespace ops：算子原型定义与注册（OP_ADD）。
 *
 * 算子原型：AddCustom(Tensor x, Tensor y) -> (Tensor z)，
 * x / y / z 均为 float16、ND 格式二维张量 [N2, N1]，z = x + y。
 */
#include <cstdint>
#include <cstddef>

#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

namespace optiling {

// 参与计算划分的 AI Core 数量（AIV Core 数）。
// Ascend 910B 为 24；若构建目标为其他处理器（如 Ascend310B3 为 8），请同步修改。
constexpr uint32_t BLOCK_NUM = 24;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入 x 为二维张量 [N2, N1]，按元素总数参与划分
    const gert::Shape *xShape = context->GetInputShape(0);
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetOriginShape().GetShapeSize());

    // 数据量少于核数时，按实际数据量设置参与计算的核数
    uint32_t blockNum = BLOCK_NUM;
    if (totalLength == 0) {
        blockNum = 1;
    } else if (totalLength < blockNum) {
        blockNum = totalLength;
    }
    context->SetSimdNumBlocks(blockNum);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    SetAddCustomTiling(*tiling, totalLength, blockNum);

    // 本算子不需要 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

// 输出 z 的 shape 与输入 x 保持一致
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出 z 的数据类型与输入 x 保持一致
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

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
            // 与根目录 CMakeLists.txt 的 ASCEND_SOC_SERIES 保持一致
            .AddConfig("ascend910b1");
    }
};

OP_ADD(AddCustom);

} // namespace ops
