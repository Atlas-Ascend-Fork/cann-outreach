#include <cstddef>
#include <cstdint>

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace {

constexpr uint32_t MAX_CORE_NUM = 8U;
constexpr uint32_t HALF_ALIGN = 16U;
constexpr uint32_t TILE_LENGTH = 2048U;

uint32_t CeilDiv(uint32_t value, uint32_t divisor)
{
    return (value + divisor - 1U) / divisor;
}

uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

}  // namespace

namespace optiling {

ge::graphStatus AddCustomTiling(gert::TilingContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    const auto* yShape = context->GetInputShape(1);
    const auto* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto& x = xShape->GetOriginShape();
    const auto& y = yShape->GetOriginShape();
    const auto& z = zShape->GetOriginShape();
    if (x.GetDimNum() != 2U || y.GetDimNum() != 2U || z.GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }
    if (x.GetShapeSize() != y.GetShapeSize() ||
        x.GetShapeSize() != z.GetShapeSize()) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t totalLength =
        static_cast<uint32_t>(x.GetShapeSize());
    uint32_t coreNum = MAX_CORE_NUM;
    if (totalLength > 0U) {
        const uint32_t alignedPerCore =
            AlignUp(CeilDiv(totalLength, MAX_CORE_NUM), HALF_ALIGN);
        coreNum = CeilDiv(totalLength, alignedPerCore);
    }
    if (coreNum == 0U) {
        coreNum = 1U;
    }

    uint32_t blockFactor = 0U;
    if (totalLength > 0U) {
        blockFactor =
            AlignUp(CeilDiv(totalLength, coreNum), HALF_ALIGN);
        coreNum = CeilDiv(totalLength, blockFactor);
    }

    AddCustomTilingData* tiling =
        context->GetTilingData<AddCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = totalLength;
    tiling->blockFactor = blockFactor;
    tiling->tileLength = TILE_LENGTH;

    context->SetBlockDim(coreNum);
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ops {

ge::graphStatus InferShapeAddCustom(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* yShape = context->GetInputShape(1);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != yShape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < xShape->GetDimNum(); ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    zShape->SetDimNum(xShape->GetDimNum());
    for (size_t i = 0U; i < xShape->GetDimNum(); ++i) {
        zShape->SetDim(i, xShape->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeAddCustom(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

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

        this->SetInferShape(InferShapeAddCustom)
            .SetInferDataType(InferDataTypeAddCustom);
        this->AICore().SetTiling(optiling::AddCustomTiling);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
