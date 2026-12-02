/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

#include <algorithm>
#include <limits>

namespace optiling {

constexpr uint32_t BLOCK_DIM = 8;
constexpr uint32_t TILE_NUM = 8;

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* inputShape = context->GetInputShape(0);
    if (inputDesc == nullptr || inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }

    const auto& storageShape = inputShape->GetStorageShape();
    uint32_t totalLength = 1;
    for (size_t axis = 0; axis < storageShape.GetDimNum(); ++axis) {
        const int64_t dim = storageShape.GetDim(axis);
        if (dim <= 0 || dim > std::numeric_limits<uint32_t>::max() / totalLength) {
            return ge::GRAPH_FAILED;
        }
        totalLength *= static_cast<uint32_t>(dim);
    }

    for (size_t index = 1; index < 3; ++index) {
        const auto* shape = context->GetInputShape(index);
        const auto* desc = context->GetInputDesc(index);
        if (shape == nullptr || desc == nullptr || desc->GetDataType() != dtype) {
            return ge::GRAPH_FAILED;
        }
        const auto& otherShape = shape->GetStorageShape();
        if (otherShape.GetDimNum() != storageShape.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t axis = 0; axis < storageShape.GetDimNum(); ++axis) {
            if (otherShape.GetDim(axis) != storageShape.GetDim(axis)) {
                return ge::GRAPH_FAILED;
            }
        }
    }

    const auto* attrs = context->GetAttrs();
    const float* value = attrs == nullptr ? nullptr : attrs->GetAttrPointer<float>(0);
    auto* tiling = context->GetTilingData<AddcmulTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (value == nullptr || tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;
    tiling->value = *value;
    const uint32_t schMode = dtype == ge::DT_FLOAT ? ADDCMUL_TPL_SCH_MODE_1 : ADDCMUL_TPL_SCH_MODE_0;
    ASCENDC_TPL_SEL_PARAM(context, schMode);
    const uint32_t elementBytes = dtype == ge::DT_FLOAT ? 4 : 2;
    const uint32_t alignElements = ADDCMUL_COPY_ALIGN_BYTES / elementBytes;
    const uint32_t alignedUnits = 1 + (totalLength - 1) / alignElements;
    context->SetBlockDim(std::min(BLOCK_DIM, alignedUnits));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
