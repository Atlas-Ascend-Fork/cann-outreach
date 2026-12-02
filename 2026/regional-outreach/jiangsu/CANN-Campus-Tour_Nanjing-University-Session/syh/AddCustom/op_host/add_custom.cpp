/**
 * @file add_custom.cpp
 * @brief add_custom 算子 host 侧实现：算子原型注册、shape/数据类型推导、tiling
 */
#include <cstdint>

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8;  // 使用的 AI Core 个数
const uint32_t TILE_NUM = 32;  // 每核预期切分的块数（kernel 侧还会按 UB 容量进一步封顶）

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    TilingData* tiling = context->GetTilingData<TilingData>();

    // 由输入 shape 计算元素总数（ND 格式下 storage shape 与 origin shape 一致）
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::StorageShape& xStorage = xShape->GetStorageShape();
    uint32_t totalLength = 1;
    for (int32_t i = 0; i < xStorage.GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xStorage.GetDim(i));
    }

    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;
    context->SetBlockDim(totalLength == 0 ? 1 : BLOCK_DIM);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// z 的 shape 与输入 x 的 shape 保持一致
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// z 的数据类型与输入 x 的数据类型保持一致
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            // 目标芯片型号：昇腾 910B（按实际芯片修改，见 README「芯片适配」）
            .AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);
} // namespace ops
