/*
 * add_custom 算子 Host 侧实现：
 *   1. 算子注册（输入/输出、数据类型、数据格式）；
 *   2. Shape 推导与数据类型推导；
 *   3. Tiling 切分策略（多核 + 多 tile）。
 *
 * 算子功能：z = x + y，逐元素加法。
 * 数据类型：float16；数据格式：ND；Shape：二维 [N2, N1]（也兼容任意维 ND）。
 */
#include "add_custom_tiling.h"

#include "register/op_def_registry.h"

namespace {

// 最大并行 AI Core 数
constexpr uint32_t MAX_CORE_NUM = 40;
// 每个 AI Core 期望处理的 tile 数
constexpr uint32_t TILE_NUM = 8;
// float16 为 2 字节，单次搬运按 32B 对齐 => 16 个元素
constexpr uint32_t ALIGN_NUM = 16;

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* xShape = context->GetInputShape(0)->GetStorageShape();
    uint64_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetDimNum(); ++i) {
        totalLength *= static_cast<uint64_t>(xShape->GetDim(i));
    }
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // 目标：每个 core 约处理 TILE_NUM 个 tile，tile 长度按 ALIGN_NUM 向上对齐
    uint64_t unit = static_cast<uint64_t>(MAX_CORE_NUM) * TILE_NUM;
    uint32_t tileLength =
        static_cast<uint32_t>((totalLength + unit - 1) / unit);
    tileLength = (tileLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    if (tileLength < ALIGN_NUM) {
        tileLength = ALIGN_NUM;
    }

    uint32_t numTiles =
        static_cast<uint32_t>((totalLength + tileLength - 1) / tileLength);
    uint32_t blockDim = numTiles < MAX_CORE_NUM ? numTiles : MAX_CORE_NUM;
    if (blockDim == 0) {
        blockDim = 1;
    }
    uint32_t tileNumPerCore = (numTiles + blockDim - 1) / blockDim;

    AddCustomTilingData tiling;
    tiling.totalLength = static_cast<uint32_t>(totalLength);
    tiling.tileLength = tileLength;
    tiling.numTiles = numTiles;
    tiling.tileNumPerCore = tileNumPerCore;
    tiling.blockDim = blockDim;

    context->SetBlockDim(blockDim);
    context->SetWorkspaceSize(0);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->SetTilingKey(1);
    return ge::GRAPH_SUCCESS;
}

graphStatus InferShapeFunc(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

graphStatus InferDataTypeFunc(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(InferShapeFunc);
        this->SetInferDataType(InferDataTypeFunc);
        this->SetTiling(TilingFunc);
    }
};

OP_ADD(AddCustom);

} // namespace ops
